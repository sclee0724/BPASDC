"""Regressions for manual grads, AMP masters, channels-last, and Adam state."""
import copy
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from test_v76 import neural_setup
import torch
import bpasdc_v6_engine as core
from v76_optimizer import assign_gradients,parameter_buffer,normalize_optimizer_state,tensor_contract,optimizer_contract_probe
from v76_training import make_optimizer,update


class OptimizerFixTests(unittest.TestCase):
    def test_nchw_gradient_is_copied_to_exact_channels_last_stride(self):
        p=torch.nn.Parameter(torch.randn(5,3,3,3).to(memory_format=torch.channels_last))
        g=torch.randn_like(p).contiguous()
        self.assertNotEqual(p.stride(),g.stride())
        # This reproduces the old manual assignment's stride mismatch, without
        # claiming to have executed the user's CUDA kernel on this CPU host.
        p.grad=g
        self.assertNotEqual(p.stride(),p.grad.stride())
        count=assign_gradients([p],[g])
        self.assertEqual(count,1);self.assertEqual(p.stride(),p.grad.stride())
        torch.testing.assert_close(p.grad,g,rtol=0,atol=0)
        self.assertNotEqual(p.grad.data_ptr(),g.data_ptr())

    def test_bfloat16_supplied_gradient_uses_float32_master_dtype(self):
        p=torch.nn.Parameter(torch.randn(3,4))
        g=torch.randn(3,4,dtype=torch.bfloat16)
        assign_gradients([p],[g])
        self.assertEqual(p.grad.dtype,p.dtype)
        self.assertEqual(p.grad.device,p.device)
        torch.testing.assert_close(p.grad,g.float(),rtol=0,atol=0)

    def test_transposed_and_size_one_strides_are_preserved_exactly(self):
        parameters=[torch.nn.Parameter(torch.randn(4,3).t()),
            torch.nn.Parameter(torch.empty_strided((2,1,4),(4,1,1)).normal_())]
        for p in parameters:
            g=torch.randn(p.shape)
            assign_gradients([p],[g])
            self.assertEqual(p.stride(),p.grad.stride())
            torch.testing.assert_close(p.grad,g,rtol=0,atol=0)

    def test_invalid_gradient_shape_or_count_rejected(self):
        p=torch.nn.Parameter(torch.ones(3,4))
        with self.assertRaises(ValueError):assign_gradients([p],[])
        with self.assertRaises(ValueError):assign_gradients([p],[torch.ones(4,3)])
        assign_gradients([p],[None]);self.assertIsNone(p.grad)

    def test_backend_creation_never_selects_fused(self):
        a,c,m,cls,t,data=neural_setup()
        optimizer,_=make_optimizer(m,dict(lr=1e-4),'joint')
        self.assertTrue(all(g['fused'] is False and g['foreach'] is True for g in optimizer.param_groups))

    def test_moment_dtype_stride_and_backend_are_normalized_on_resume(self):
        p=torch.nn.Parameter(torch.randn(5,3,3,3).to(memory_format=torch.channels_last))
        optimizer=torch.optim.AdamW([p],lr=1e-3,fused=False,foreach=True)
        assign_gradients([p],[torch.randn(p.shape)])
        optimizer.step()
        original=optimizer.state[p]['exp_avg'].detach().clone()
        optimizer.state[p]['exp_avg']=original.double().contiguous()
        optimizer.state[p]['exp_avg_sq']=optimizer.state[p]['exp_avg_sq'].double().contiguous()
        optimizer.param_groups[0].update(fused=True,foreach=False,capturable=True)
        self.assertFalse(tensor_contract(optimizer)['passed'])
        self.assertEqual(normalize_optimizer_state(optimizer),2)
        self.assertTrue(tensor_contract(optimizer)['passed'])
        torch.testing.assert_close(optimizer.state[p]['exp_avg'],original,rtol=0,atol=0)
        optimizer.step()
        self.assertTrue(tensor_contract(optimizer)['passed'])

    def test_cpu_bfloat16_autocast_with_float32_channels_last_master(self):
        layer=torch.nn.Conv2d(8,16,3,padding=1).to(memory_format=torch.channels_last)
        optimizer=torch.optim.AdamW(layer.parameters(),lr=1e-3,fused=False,foreach=True)
        x=torch.randn(2,8,8,8).to(memory_format=torch.channels_last)
        with torch.autocast('cpu',dtype=torch.bfloat16):
            result=layer(x)
            loss=result.float().square().mean()
        self.assertEqual(result.dtype,torch.bfloat16)
        gradients=torch.autograd.grad(loss,list(layer.parameters()))
        assign_gradients(layer.parameters(),[g.contiguous() for g in gradients])
        optimizer.step()
        self.assertEqual(layer.weight.dtype,torch.float32)
        self.assertTrue(tensor_contract(optimizer)['passed'])

    def test_tiny_probe_checks_first_and_restored_update(self):
        result=optimizer_contract_probe('cpu')
        self.assertTrue(result['first_update']['passed'])
        self.assertTrue(result['resumed_update']['passed'])
        self.assertGreater(result['changed_layout_inputs'],0)

    def test_real_model_adapter_and_joint_channels_last_tensor_contract(self):
        a,c,m,cls,t,data=neural_setup()
        m.to(memory_format=torch.channels_last);t.to(memory_format=torch.channels_last)
        m.channels_last=t.channels_last=True
        for scope in ('adapter','joint'):
            optimizer,_=make_optimizer(m,dict(lr=1e-4),scope)
            ema=core.EMA(m,.9)
            x,y=next(iter(core.epoch_loader(data['train'],c,0,0)))
            update(m,t,cls,ema,optimizer,x,y,c,a,dict(task_ratio=1.),0)
            result=tensor_contract(optimizer)
            self.assertTrue(result['passed'],result['mismatches'][:2])
            self.assertGreater(result['gradients'],0)
            self.assertEqual(result['moments'],2*result['gradients'])


if __name__=='__main__':
    unittest.main(verbosity=2)
