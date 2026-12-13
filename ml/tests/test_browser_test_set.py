import csv

from src.make_browser_test_set import main, pick_videos


def test_only_test_split_videos_are_picked_and_repeatably() -> None:
    rows = [{"video_id": str(i), "gloss": f"S{i % 3}", "split": "test" if i % 2 == 0 else "train"} for i in range(20)]
    paths = {str(i): f"data/{i}.mp4" for i in range(20)}
    a = pick_videos(rows, paths, 5, seed=1)
    assert len(a) == 5 and all(int(v) % 2 == 0 for _, v, _ in a)
    assert a == pick_videos(rows, paths, 5, seed=1)
    assert a != pick_videos(rows, paths, 5, seed=2)
    assert len(pick_videos(rows, {"0": "data/0.mp4"}, 5, seed=1)) == 1  # skips videos missing from the manifest


def test_cli_copies_files_with_the_answer_in_the_name(tmp_path, monkeypatch) -> None:
    vids = tmp_path / "vids"
    (vids / "data").mkdir(parents=True)
    splits = tmp_path / "splits.csv"
    with open(splits, "w", newline="") as f, open(vids / "manifest.csv", "w", newline="") as m:
        w, mw = csv.writer(f), csv.writer(m)
        w.writerow(["video_id", "gloss", "split"])
        mw.writerow(["our_gloss", "wlasl_gloss", "filepath", "tags"])
        for i, g in enumerate(["THANK_YOU", "HELP", "YES"]):
            (vids / "data" / f"{i}.mp4").write_bytes(b"x")
            w.writerow([str(i), g, "test"])
            mw.writerow([g, g.lower(), f"data/{i}.mp4", ""])
    out = tmp_path / "out"
    monkeypatch.setattr("sys.argv", ["x", "--count", "2", "--videos", str(vids), "--splits", str(splits), "--out", str(out)])
    main()
    names = sorted(p.name for p in out.iterdir())
    assert len(names) == 2 and all("__" in n and n.endswith(".mp4") for n in names)
