"""Manual-gradient contract for channels-last FP32 masters and AMP forward.

PyTorch 2.7 fused AdamW checks sizes AND strides, in addition to dtype/device.
Do not retry a failing optimizer.step: it might have already updated parameters.
Select the non-fused foreach implementation before the first update instead.
"""
import torch


@torch.no_grad()
def parameter_buffer(parameter, value):
    if parameter.layout != torch.strided or value.layout != torch.strided:
        raise ValueError('Dense strided parameters and projected gradients required')
    if value.shape != parameter.shape:
        raise ValueError('Projected gradient/state shape differs from parameter')
    # empty_like(preserve_format) may canonicalize size-one dimension strides.
    # Explicit strides give exactly the parameter's storage order in all dims.
    result = torch.empty_strided(parameter.size(), parameter.stride(),
        device=parameter.device, dtype=parameter.dtype)
    result.copy_(value.detach().to(device=parameter.device,dtype=parameter.dtype))
    return result


@torch.no_grad()
def assign_gradients(parameters, gradients):
    parameters,gradients = list(parameters),list(gradients)
    if len(parameters)!=len(gradients):
        raise ValueError('Parameter/gradient count mismatch')
    corrected = 0
    for parameter,gradient in zip(parameters,gradients):
        if gradient is None:
            parameter.grad = None
            continue
        corrected += int(gradient.dtype!=parameter.dtype or gradient.device!=parameter.device
            or gradient.stride()!=parameter.stride())
        parameter.grad = parameter_buffer(parameter,gradient)
    return corrected


@torch.no_grad()
def normalize_optimizer_state(optimizer):
    """Keep resume on foreach and align moment tensors once after loading."""
    repaired = 0
    for group in optimizer.param_groups:
        group['fused'] = False
        group['foreach'] = True
        group['capturable'] = False
        for parameter in group['params']:
            state = optimizer.state.get(parameter,{})
            for name in ('exp_avg','exp_avg_sq','max_exp_avg_sq'):
                value = state.get(name)
                if value is not None and (value.dtype!=parameter.dtype or value.device!=parameter.device
                        or value.layout!=parameter.layout or value.stride()!=parameter.stride()):
                    state[name] = parameter_buffer(parameter,value)
                    repaired += 1
            # Non-capturable foreach initializes its step scalar on CPU.
            if isinstance(state.get('step'),torch.Tensor) and state['step'].device.type!='cpu':
                state['step'] = state['step'].detach().cpu()
    return repaired


def tensor_contract(optimizer):
    gradients = moments = 0
    mismatches = []
    for group_index,group in enumerate(optimizer.param_groups):
        if group.get('fused') is not False or group.get('foreach') is not True:
            mismatches.append(dict(group=group_index,problem='optimizer backend changed'))
        for index,parameter in enumerate(group['params']):
            values = dict(grad=parameter.grad,**{k:v for k,v in optimizer.state.get(parameter,{}).items()
                if k in ('exp_avg','exp_avg_sq','max_exp_avg_sq')})
            for name,value in values.items():
                if value is None:
                    continue
                gradients += int(name=='grad')
                moments += int(name!='grad')
                if (value.shape!=parameter.shape or value.dtype!=parameter.dtype or value.device!=parameter.device
                        or value.layout!=parameter.layout or value.stride()!=parameter.stride()):
                    mismatches.append(dict(group=group_index,index=index,tensor=name,
                        parameter_dtype=str(parameter.dtype),value_dtype=str(value.dtype),
                        parameter_device=str(parameter.device),value_device=str(value.device),
                        parameter_stride=list(parameter.stride()),value_stride=list(value.stride())))
    return dict(backend='AdamW foreach',fused=False,gradients=gradients,moments=moments,
        mismatches=mismatches,passed=not mismatches)


def optimizer_contract_probe(device):
    """Tiny AMP/channels-last/restore check, independent of CIFAR/source weights."""
    device = torch.device(device)
    cuda_devices = [torch.cuda.current_device()] if device.type=='cuda' else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(761)
        layer = torch.nn.Conv2d(8,16,3,padding=1).to(device,memory_format=torch.channels_last)
        optimizer = torch.optim.AdamW(layer.parameters(),lr=1e-3,fused=False,foreach=True)
        image = torch.randn(2,8,8,8,device=device).to(memory_format=torch.channels_last)
        before = layer.weight.detach().clone()
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
            output = layer(image)
            loss = output.float().square().mean()
        gradients = torch.autograd.grad(loss,list(layer.parameters()))
        # Deliberately present NCHW gradients to channels-last FP32 parameters.
        gradients = [g.contiguous() for g in gradients]
        changed_layout = assign_gradients(layer.parameters(),gradients)
        torch.nn.utils.clip_grad_norm_(layer.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        first = tensor_contract(optimizer)
        checkpoint = optimizer.state_dict()
        restored = torch.optim.AdamW(layer.parameters(),lr=1e-3,fused=False,foreach=True)
        restored.load_state_dict(checkpoint)
        normalize_optimizer_state(restored)
        assign_gradients(layer.parameters(),gradients)
        restored.step()
        second = tensor_contract(restored)
        updated = not torch.equal(before,layer.weight.detach())
        if not first['passed'] or not second['passed'] or not updated or changed_layout<1:
            raise RuntimeError('AMP/channels-last optimizer contract probe failed')
        return dict(device=str(device),amp_forward=device.type=='cuda',master_dtype=str(layer.weight.dtype),
            changed_layout_inputs=changed_layout,first_update=first,resumed_update=second,
            parameter_updated=updated,torch=str(torch.__version__),
            h200_training_performance_claim=False)
