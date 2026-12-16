"""Tests of the user profile store and its CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from openmind_core.cli import app
from openmind_core.profiles import (
    InvalidUserIdError,
    ProfileExistsError,
    ProfileNotFoundError,
    ProfileStore,
    profiles_dir,
    validate_user_id,
)

CHANNELS = ("C3", "Cz", "C4")


@pytest.fixture
def store(tmp_path: Path) -> ProfileStore:
    root = tmp_path / "profiles"
    if any((p / ".git").exists() for p in (root, *root.parents)):
        pytest.skip("pytest tmp directory is inside a Git repository")
    return ProfileStore(root)


def _spd(n: int = 3) -> np.ndarray:
    a = np.random.default_rng(0).normal(size=(n, n))
    return a @ a.T + n * np.eye(n)


@pytest.mark.parametrize("user", ["P01", "P12", "P100"])
def test_valid_ids(user: str) -> None:
    assert validate_user_id(user) == user


@pytest.mark.parametrize("user", ["alice", "Thomas", "P1", "p01", "P01 ", "../P01", "P01/x", ""])
def test_names_refused(user: str) -> None:
    with pytest.raises(InvalidUserIdError, match="pseudonymized"):
        validate_user_id(user)


def test_every_method_validates_id(store: ProfileStore) -> None:
    for call in (
        lambda: store.create("alice"),
        lambda: store.get("alice"),
        lambda: store.exists("alice"),
        lambda: store.update("alice", model="m"),
        lambda: store.delete("alice"),
        lambda: store.load_reference("alice"),
        lambda: store.scores("alice"),
        lambda: store.append_score("alice", {}),
        lambda: store.weights_dir("alice"),
    ):
        with pytest.raises(InvalidUserIdError):
            call()


def test_round_trip(store: ProfileStore) -> None:
    created = store.create("P02", channels=["C3", "Cz"], srate=250.0, model="base")
    store.create("P01")
    assert store.exists("P02")
    assert store.get("P02") == created
    assert created.channels == ("C3", "Cz")
    assert [p.user for p in store.list()] == ["P01", "P02"]
    with pytest.raises(ProfileExistsError):
        store.create("P02")
    assert store.create("P02", exist_ok=True) == created
    updated = store.update("P02", model="personal", notes={"a": 1})
    assert updated.model == "personal"
    assert updated.updated >= created.updated
    assert updated.created == created.created
    assert store.get("P02").notes == {"a": 1}
    with pytest.raises(TypeError):
        store.update("P02", user="P09")
    with pytest.raises(ProfileNotFoundError):
        store.get("P09")


def test_list_empty_root(tmp_path: Path) -> None:
    assert ProfileStore(tmp_path / "missing").list() == []


def test_delete_removes_everything(store: ProfileStore) -> None:
    store.create("P01")
    store.save_reference("P01", _spd(), CHANNELS)
    store.append_score("P01", {"score": 1})
    (store.weights_dir("P01", create=True) / "w.pt").write_bytes(b"x")
    count = store.delete("P01")
    assert count == 4
    assert not (store.root / "P01").exists()
    assert not store.exists("P01")
    with pytest.raises(ProfileNotFoundError):
        store.delete("P01")


def test_reference_round_trip(store: ProfileStore) -> None:
    store.create("P01")
    assert store.load_reference("P01") is None
    cov = _spd()
    power = np.arange(6, dtype=float).reshape(3, 2)
    store.save_reference("P01", cov, CHANNELS, rest_power=power, rest_bands=["mu", "beta"])
    ref = store.load_reference("P01")
    assert ref is not None
    np.testing.assert_allclose(ref.covariance, cov)
    assert ref.channels == CHANNELS
    assert ref.rest_bands == ("mu", "beta")
    assert ref.rest_power is not None
    np.testing.assert_allclose(ref.rest_power, power)
    store.save_reference("P01", cov, CHANNELS)
    ref = store.load_reference("P01")
    assert ref is not None and ref.rest_power is None and ref.rest_bands is None


def test_invalid_reference_refused(store: ProfileStore) -> None:
    store.create("P01")
    bad = {
        "not square": (np.ones((3, 2)), CHANNELS),
        "channel mismatch": (_spd(3), ("C3", "Cz")),
        "asymmetric": (np.triu(_spd()) + 1.0, CHANNELS),
        "not positive": (-np.eye(3), CHANNELS),
        "nan": (np.full((3, 3), np.nan), CHANNELS),
    }
    for cov, names in bad.values():
        with pytest.raises(ValueError):
            store.save_reference("P01", cov, names)
    with pytest.raises(ValueError):
        store.save_reference("P01", _spd(), CHANNELS, rest_power=np.ones((3, 2)))
    with pytest.raises(ValueError):
        store.save_reference(
            "P01", _spd(), CHANNELS, rest_power=np.ones((2, 2)), rest_bands=["mu", "beta"]
        )
    assert store.load_reference("P01") is None


def test_scores(store: ProfileStore) -> None:
    store.create("P01")
    assert store.scores("P01") == []
    store.append_score("P01", {"score": 10, "ts": 1.0})
    store.append_score("P01", {"score": 20})
    scores = store.scores("P01")
    assert [s["score"] for s in scores] == [10, 20]
    assert scores[0]["ts"] == 1.0
    assert "ts" in scores[1]
    lines = (store.root / "P01" / "scores.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2


def test_refuses_root_inside_git_repo(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    with pytest.raises(ValueError, match="Git"):
        ProfileStore(repo / "data" / "profiles")


def test_atomic_write_leaves_no_tmp(store: ProfileStore) -> None:
    store.create("P01")
    store.update("P01", model="m")
    store.save_reference("P01", _spd(), CHANNELS)
    names = sorted(p.name for p in (store.root / "P01").iterdir())
    assert names == ["profile.json", "reference.npz"]
    assert (
        json.loads((store.root / "P01" / "profile.json").read_text(encoding="utf-8"))["model"]
        == "m"
    )


def test_profiles_dir_uses_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPENMIND_DATA_DIR", str(tmp_path))
    assert profiles_dir() == tmp_path / "profiles"


@pytest.fixture
def cli_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    if any((p / ".git").exists() for p in (tmp_path, *tmp_path.parents)):
        pytest.skip("pytest tmp directory is inside a Git repository")
    monkeypatch.setenv("OPENMIND_DATA_DIR", str(tmp_path))
    return tmp_path


def test_cli_flow(cli_env: Path) -> None:
    runner = CliRunner()
    assert "no profiles" in runner.invoke(app, ["profile", "list"]).output
    result = runner.invoke(
        app,
        ["profile", "create", "P01", "--model", "base", "--srate", "250", "--channels", "C3,Cz"],
    )
    assert result.exit_code == 0, result.output
    store = ProfileStore()
    store.save_reference("P01", _spd(2), ("C3", "Cz"))
    store.append_score("P01", {"score": 42})
    listing = runner.invoke(app, ["profile", "list"]).output
    assert "P01" in listing and "base" in listing and "yes" in listing
    shown = runner.invoke(app, ["profile", "show", "P01"]).output
    assert "C3,Cz" in shown and '"score": 42' in shown
    # Declining the confirmation keeps the profile.
    declined = runner.invoke(app, ["profile", "delete", "P01"], input="n\n")
    assert declined.exit_code != 0
    assert store.exists("P01")
    result = runner.invoke(app, ["profile", "delete", "P01", "--yes"])
    assert result.exit_code == 0
    assert "3 files removed" in result.output
    assert not store.exists("P01")


def test_cli_show_json(cli_env: Path) -> None:
    runner = CliRunner()
    runner.invoke(app, ["profile", "create", "P01", "--srate", "250", "--channels", "C3,Cz"])
    keys = {
        "user",
        "created",
        "updated",
        "model",
        "srate",
        "channels",
        "jaw_min_peak_db",
        "notes",
        "reference",
        "scores",
        "last_score",
    }
    # Without a reference or scores
    result = runner.invoke(app, ["profile", "show", "P01", "--json"])
    assert result.exit_code == 0, result.output
    shown = json.loads(result.output)
    assert set(shown) == keys
    assert shown["user"] == "P01" and shown["channels"] == ["C3", "Cz"]
    assert shown["srate"] == 250 and shown["model"] is None
    assert shown["reference"] is None
    assert shown["scores"] == 0 and shown["last_score"] is None
    # With a reference and scores, and nothing secret
    store = ProfileStore()
    store.save_reference("P01", _spd(2), ("C3", "Cz"))
    store.append_score("P01", {"score": 41})
    store.append_score("P01", {"score": 42})
    result = runner.invoke(app, ["profile", "show", "P01", "--json"])
    assert result.exit_code == 0, result.output
    shown = json.loads(result.output)
    assert set(shown) == keys
    assert shown["reference"] == ["C3", "Cz"]
    assert shown["scores"] == 2 and shown["last_score"]["score"] == 42
    assert "covariance" not in result.output and "key" not in result.output
    # The plain output is unchanged
    assert runner.invoke(app, ["profile", "show", "P01"]).output.startswith("user       P01")
    # Errors keep their message and exit code
    result = runner.invoke(app, ["profile", "show", "P09", "--json"])
    assert result.exit_code == 1 and "error:" in result.output


def test_cli_errors(cli_env: Path) -> None:
    runner = CliRunner()
    for args in (
        ["profile", "create", "alice"],
        ["profile", "show", "P09"],
        ["profile", "delete", "P09", "--yes"],
    ):
        result = runner.invoke(app, args)
        assert result.exit_code == 1
        assert "error:" in result.output
        assert "Traceback" not in result.output
    runner.invoke(app, ["profile", "create", "P01"])
    assert runner.invoke(app, ["profile", "create", "P01"]).exit_code == 1


def test_cli_refuses_git_data_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    monkeypatch.setenv("OPENMIND_DATA_DIR", str(tmp_path))
    result = CliRunner().invoke(app, ["profile", "list"])
    assert result.exit_code == 1
    assert "Git" in result.output


def test_jaw_level_round_trip(store: ProfileStore) -> None:
    store.create("P05")
    assert store.get("P05").jaw_min_peak_db is None
    store.update("P05", jaw_min_peak_db=15.5)
    assert store.get("P05").jaw_min_peak_db == 15.5


# -- encryption at rest (optional extra) -----------------------------------------


def _key() -> str:
    pytest.importorskip("cryptography")
    from openmind_core.profiles import generate_key

    return generate_key()


def test_encrypted_round_trip_and_nothing_readable_on_disk(tmp_path: Path) -> None:
    key = _key()
    root = tmp_path / "profiles"
    if any((p / ".git").exists() for p in (root, *root.parents)):
        pytest.skip("pytest tmp directory is inside a Git repository")
    store = ProfileStore(root, key=key)
    assert store.encrypted
    store.create("P07", channels=CHANNELS, srate=250.0)
    store.save_reference("P07", _spd(), CHANNELS)
    store.append_score("P07", {"accuracy": 0.8})
    store.update("P07", jaw_min_peak_db=14.0)
    for name in ("profile.json", "reference.npz", "scores.jsonl"):
        raw = (root / "P07" / name).read_bytes()
        assert raw.startswith(b"gAAAA"), name
        assert b"P07" not in raw and b"accuracy" not in raw
    assert store.get("P07").jaw_min_peak_db == 14.0
    reference = store.load_reference("P07")
    assert reference is not None and reference.channels == CHANNELS
    np.testing.assert_allclose(reference.covariance, _spd())
    assert [s["accuracy"] for s in store.scores("P07")] == [0.8]


def test_missing_or_wrong_key_is_a_clear_error(tmp_path: Path) -> None:
    from openmind_core.profiles import EncryptionError, generate_key

    key = _key()
    root = tmp_path / "profiles"
    if any((p / ".git").exists() for p in (root, *root.parents)):
        pytest.skip("pytest tmp directory is inside a Git repository")
    ProfileStore(root, key=key).create("P08")
    with pytest.raises(EncryptionError, match="OPENMIND_PROFILE_KEY") as missing:
        ProfileStore(root).get("P08")
    assert key not in str(missing.value)
    with pytest.raises(EncryptionError, match="wrong key") as wrong:
        ProfileStore(root, key=generate_key()).get("P08")
    assert key not in str(wrong.value)
    with pytest.raises(EncryptionError, match="invalid profile key"):
        ProfileStore(root, key="not-a-key")


def test_key_from_the_environment_and_clear_files_stay_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = _key()
    root = tmp_path / "profiles"
    if any((p / ".git").exists() for p in (root, *root.parents)):
        pytest.skip("pytest tmp directory is inside a Git repository")
    ProfileStore(root).create("P09")  # written in clear
    monkeypatch.setenv("OPENMIND_PROFILE_KEY", key)
    store = ProfileStore(root)
    assert store.encrypted
    assert store.get("P09").user == "P09"  # a clear profile is still read
    store.update("P09", model="m")  # and re-written encrypted
    assert (root / "P09" / "profile.json").read_bytes().startswith(b"gAAAA")


def test_without_the_extra_a_key_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import builtins

    from openmind_core.profiles import EncryptionError

    real_import = builtins.__import__

    def no_cryptography(name: str, *args: object, **kwargs: object) -> object:
        if name.startswith("cryptography"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", no_cryptography)
    root = tmp_path / "profiles"
    if any((p / ".git").exists() for p in (root, *root.parents)):
        pytest.skip("pytest tmp directory is inside a Git repository")
    with pytest.raises(EncryptionError, match="encryption"):
        ProfileStore(root, key="anything")
    assert not ProfileStore(root).encrypted  # no key: plain profiles keep working


def test_cli_reports_an_encrypted_profile_without_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = _key()
    if any((p / ".git").exists() for p in (tmp_path, *tmp_path.parents)):
        pytest.skip("pytest tmp directory is inside a Git repository")
    monkeypatch.setenv("OPENMIND_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OPENMIND_PROFILE_KEY", key)
    runner = CliRunner()
    assert runner.invoke(app, ["profile", "create", "P10"]).exit_code == 0
    assert runner.invoke(app, ["profile", "show", "P10"]).exit_code == 0
    monkeypatch.delenv("OPENMIND_PROFILE_KEY")
    for command in (["profile", "show", "P10"], ["profile", "list"]):
        result = runner.invoke(app, command)
        assert result.exit_code == 1 and "encrypted" in result.output
    assert runner.invoke(app, ["profile", "new-key"]).exit_code == 0
