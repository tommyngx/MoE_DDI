import json
import zipfile

from moeddi.build import hf_fetch

MAPPING = {
    "Dataset/DDI2025/": "DDI2025",
    "Dataset/DDI_FDA2026/": "FDA_DDI_92",
    "Dataset/DeepDDI/": "DeepDDI",
    "Dataset/README.md": "DATASET_README.md",
}


def make_zip(path):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("Dataset/DDI2025/train.csv", "a,b\n1,2\n" * 50)
        archive.writestr("Dataset/DDI_FDA2026/final/x.csv", "x\n1\n")
        archive.writestr("Dataset/DeepDDI/data/y.txt", "y")
        archive.writestr("Dataset/README.md", "readme")
        archive.writestr("Dataset/.DS_Store", "junk")
        archive.writestr("__MACOSX/Dataset/._DeepDDI", "junk")
        archive.writestr("Dataset/Unrelated/z.csv", "z")


def test_target_for_maps_and_skips():
    target = hf_fetch.target_for("Dataset/DDI_FDA2026/final/x.csv", MAPPING)
    assert target == "FDA_DDI_92/final/x.csv"
    assert hf_fetch.target_for("Dataset/README.md", MAPPING) == "DATASET_README.md"
    unwanted = ["__MACOSX/a", "Dataset/.DS_Store", "Dataset/DDI2025/", "Dataset/Unrelated/z.csv"]
    for skipped in unwanted:
        assert hf_fetch.target_for(skipped, MAPPING) is None


def test_unpack_then_verify_detects_changes(tmp_path):
    archive = tmp_path / "Dataset.zip"
    make_zip(archive)
    raw = tmp_path / "store" / "raw"
    assert hf_fetch.unpack(archive, raw, MAPPING) == 4
    assert (raw / "FDA_DDI_92" / "final" / "x.csv").read_text() == "x\n1\n"
    assert not (raw / "Unrelated").exists()
    assert hf_fetch.verify(archive, raw, MAPPING) == (4, [])
    (raw / "DeepDDI" / "data" / "y.txt").write_text("Y")
    (raw / "DDI2025" / "train.csv").unlink()
    checked, problems = hf_fetch.verify(archive, raw, MAPPING)
    assert checked == 4 and sorted(problems) == ["DDI2025/train.csv", "DeepDDI/data/y.txt"]
    # a re-run repairs exactly the damaged files
    hf_fetch.unpack(archive, raw, MAPPING)
    assert hf_fetch.verify(archive, raw, MAPPING) == (4, [])


def test_sources_file_is_complete_and_dry_run_touches_nothing(tmp_path, capsys):
    sources = hf_fetch.load_sources()
    assert len(sources["sha256"]) == 64 and sources["url"].startswith("https://huggingface.co/")
    assert set(sources["zip_prefix_to_raw"].values()) >= {"DDI2025", "DeepDDI", "FDA_DDI_92"}
    json.dumps(sources)
    assert hf_fetch.main(["--dest", str(tmp_path / "d")]) == 0
    assert "dry run" in capsys.readouterr().out
    assert not (tmp_path / "d").exists()


def test_wrong_checksum_is_refused(tmp_path):
    archive = tmp_path / "Dataset.zip"
    make_zip(archive)
    assert hf_fetch.main(["--dest", str(tmp_path / "d"), "--zip", str(archive), "--go"]) == 1
    assert not (tmp_path / "d" / "raw").exists()
