"""Windows console regression: simplified Chinese and emoji must remain printable."""
import importlib.util
import io
import sys
from pathlib import Path


def test_validation_can_print_model_unicode_with_cp950_console(monkeypatch):
    path=Path(__file__).resolve().parents[2]/"scripts/validate_flash_model.py"
    spec=importlib.util.spec_from_file_location("flash_validation_script",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    buffers=[io.BytesIO(),io.BytesIO()]
    streams=[io.TextIOWrapper(buffer,encoding="cp950") for buffer in buffers]
    text="你好，兴 😊"
    with monkeypatch.context() as patch:
        patch.setattr(sys,"stdout",streams[0])
        patch.setattr(sys,"stderr",streams[1])
        module.configure_console_encoding()
        print(text,flush=True)
        print(text,file=sys.stderr,flush=True)
    for buffer,stream in zip(buffers,streams):
        assert buffer.getvalue().decode("utf8").splitlines()==[text]
        stream.close()
