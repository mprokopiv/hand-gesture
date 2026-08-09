"""Unit tests for Stage 1b (hand_track.capture.ingest_external).

No real HEIC file is needed: the HEIC decode path is exercised by
monkeypatching `Image.open` (per the task's "mock/fixture" guidance),
since building/reading a genuine .heic fixture would require a real HEIF
encoder in the test environment.
"""

from datetime import datetime
from pathlib import Path

from PIL import Image

from hand_track.capture import ingest_external as ie


def _make_jpeg_with_orientation(path: Path, orientation: int, size: tuple[int, int] = (20, 10)) -> None:
    image = Image.new("RGB", size, color=(255, 0, 0))
    exif = Image.Exif()
    exif[0x0112] = orientation  # EXIF Orientation tag
    image.save(path, exif=exif)


def test_is_supported_image() -> None:
    assert ie.is_supported_image(Path("photo.jpg"))
    assert ie.is_supported_image(Path("photo.JPEG"))
    assert ie.is_supported_image(Path("photo.PNG"))
    assert ie.is_supported_image(Path("photo.HEIC"))
    assert not ie.is_supported_image(Path("clip.mp4"))
    assert not ie.is_supported_image(Path("notes.txt"))


def test_iter_source_images_filters_and_sorts(tmp_path: Path) -> None:
    (tmp_path / "b.png").write_bytes(b"x")
    (tmp_path / "a.jpg").write_bytes(b"x")
    (tmp_path / "ignore.txt").write_bytes(b"x")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "c.heic").write_bytes(b"x")

    found = ie.iter_source_images(tmp_path)
    assert found == sorted(found)
    assert [p.name for p in found] == ["a.jpg", "b.png", "c.heic"]


def test_make_batch_id() -> None:
    assert ie.make_batch_id(datetime(2026, 8, 9, 14, 5, 3)) == "20260809_140503"


def test_dest_filename_converts_heic_to_jpg() -> None:
    assert ie.dest_filename("batch1", Path("photo.HEIC")) == "batch1_photo.jpg"


def test_dest_filename_keeps_other_extensions() -> None:
    assert ie.dest_filename("batch1", Path("photo.PNG")) == "batch1_photo.png"
    assert ie.dest_filename("batch1", Path("IMG_0001.jpg")) == "batch1_IMG_0001.jpg"


def test_correct_orientation_bakes_exif_rotation(tmp_path: Path) -> None:
    src = tmp_path / "photo.jpg"
    _make_jpeg_with_orientation(src, orientation=6, size=(20, 10))

    with Image.open(src) as image:
        assert image.size == (20, 10)
        corrected = ie.correct_orientation(image)

    # Orientation 6 is a 90-degree-family rotation: width/height swap.
    assert corrected.size == (10, 20)
    assert corrected.getexif().get(0x0112, 1) == 1


def test_ingest_file_copies_corrects_and_namespaces(tmp_path: Path) -> None:
    source_dir = tmp_path / "src"
    source_dir.mkdir()
    src = source_dir / "IMG_0001.JPG"
    _make_jpeg_with_orientation(src, orientation=6, size=(20, 10))

    dest_dir = tmp_path / "dest"
    dest_path = ie.ingest_file(src, dest_dir, batch_id="20260809_120000")

    assert dest_path == dest_dir / "20260809_120000_IMG_0001.jpg"
    assert dest_path.exists()
    with Image.open(dest_path) as saved:
        assert saved.size == (10, 20)
    # Original is untouched (copy, not move).
    assert src.exists()


def test_ingest_directory_skips_unsupported_and_ingests_rest(tmp_path: Path) -> None:
    source_dir = tmp_path / "src"
    source_dir.mkdir()
    Image.new("RGB", (5, 5)).save(source_dir / "a.jpg")
    Image.new("RGB", (5, 5)).save(source_dir / "b.png")
    (source_dir / "notes.txt").write_text("skip me")

    dest_dir = tmp_path / "dest"
    written = ie.ingest_directory(source_dir, dest_dir, batch_id="b1")

    assert sorted(p.name for p in written) == ["b1_a.jpg", "b1_b.png"]
    assert all(p.exists() for p in written)


def test_ingest_directory_converts_heic_via_mocked_decoder(tmp_path: Path, monkeypatch) -> None:
    """HEIC decoding is mocked: Image.open() is patched to hand back a real
    in-memory image whenever it sees a .heic path, standing in for a real
    HEIF fixture."""
    source_dir = tmp_path / "src"
    source_dir.mkdir()
    (source_dir / "photo.HEIC").write_bytes(b"not a real heic payload")

    real_open = Image.open

    def fake_open(path, *args, **kwargs):
        path = Path(path)
        if path.suffix.lower() == ".heic":
            return Image.new("RGB", (8, 8), color=(0, 255, 0))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(ie.Image, "open", fake_open)

    dest_dir = tmp_path / "dest"
    written = ie.ingest_directory(source_dir, dest_dir, batch_id="b1")

    assert len(written) == 1
    assert written[0].name == "b1_photo.jpg"
    assert written[0].suffix == ".jpg"
    assert written[0].exists()
