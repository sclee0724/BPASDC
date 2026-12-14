"""Apply public display names when rendering new experimental figures."""

from pathlib import Path
import re


def public_label(value):
    return re.sub(r"\b[Vv]\d+(?:\.\d+)*\b", "BPASDC", value)


def install():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.text import Text

    original = Figure.savefig
    if getattr(original, "bpasdc_public_names", False):
        return

    def save(figure, filename, *args, **kwargs):
        for item in figure.findobj(Text):
            value = item.get_text()
            renamed = public_label(value)
            if renamed != value:
                item.set_text(renamed)
        if isinstance(filename, (str, Path)):
            path = Path(filename)
            renamed = re.sub(r"^[Vv]\d+(?:\.\d+)*[_ -]*", "", path.name)
            filename = path.with_name(renamed)
        return original(figure, filename, *args, **kwargs)

    save.bpasdc_public_names = True
    Figure.savefig = save

