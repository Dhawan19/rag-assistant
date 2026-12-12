import fitz
import pytest

from ingestion.loader import load_file


def test_csv_cleaning():
    data = b"question,answer\nA,B\nA,B\nC,\n"
    assert len(load_file("a.csv", data)) == 1


def test_json_txt_pdf():
    assert load_file("a.json", b'[{"name": "x"}]')
    assert load_file("a.txt", b"hello world")
    pdf = fitz.open()
    pdf.new_page().insert_text((72, 72), "hello")
    assert load_file("a.pdf", pdf.tobytes())[0].metadata["location"] == "page 1"


@pytest.mark.parametrize("name,data", [("a.exe", b"x"), ("a.pdf", b"x"), ("a.txt", b"")])
def test_rejects_bad_files(name, data):
    with pytest.raises(ValueError):
        load_file(name, data)
