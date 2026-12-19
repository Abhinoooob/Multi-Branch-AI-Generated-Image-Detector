"""Makes `import src.branch2_sam` work from the repo root and fakes the two things that need internet:
the Hugging Face dataset and the SAM 2 weights (a randomly initialised SAM 2 is used instead)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(scope="session", autouse=True)
def offline(request):
    import datasets
    import transformers
    from tests.synthetic import make_defactify

    dsd = datasets.DatasetDict(train=make_defactify(40, 14, 0), validation=make_defactify(16, 6, 1),
                               test=make_defactify(16, 6, 2))

    def fake_load_dataset(*args, **kwargs):
        return dsd[kwargs["split"]] if "split" in kwargs else dsd

    mp = pytest.MonkeyPatch()
    mp.setattr(datasets, "load_dataset", fake_load_dataset)
    mp.setattr(transformers.Sam2Model, "from_pretrained",
               classmethod(lambda cls, *a, **k: cls(transformers.Sam2Config())))
    yield dsd
    mp.undo()
