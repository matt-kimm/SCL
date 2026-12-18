"""Project-folder discovery rules from the supplied seismic workflow."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectFiles:
    root: str
    segy: str | None
    owt_csv: str | None
    top_surface: str | None
    bottom_surface: str | None
    las_files: tuple[str, ...]
    wavelet: str | None
    inclinometry: str | None
    inclinometry_note: str

    @property
    def missing_required(self) -> tuple[str, ...]:
        missing = []
        if not self.segy:
            missing.append("куб SEG-Y (.sgy/.segy)")
        if not self.owt_csv:
            missing.append("OWT.csv")
        if not self.top_surface:
            missing.append("поверхность кровли (top*.irap/.txt)")
        if not self.bottom_surface:
            missing.append("поверхность подошвы (bot*.irap/.txt)")
        if not self.las_files:
            missing.append("LAS-файлы в папке сценариев")
        return tuple(missing)

    @property
    def ready(self) -> bool:
        return not self.missing_required


def scan_project(root: str) -> ProjectFiles:
    """Find the required and optional inputs using the script's documented rules."""
    base = Path(root).expanduser().resolve()
    if not base.is_dir():
        raise NotADirectoryError(f"Папка проекта не найдена: {base}")

    paths = list(base.rglob("*"))
    files = [path for path in paths if path.is_file()]
    dirs = [path for path in paths if path.is_dir()]

    def find_file(predicate, preferred=()):
        matches = [path for path in files if predicate(path)]
        if not matches:
            return None
        priority = {name.casefold(): index for index, name in enumerate(preferred)}
        matches.sort(key=lambda path: (priority.get(path.name.casefold(), len(priority)), str(path).casefold()))
        return str(matches[0])

    segy = find_file(
        lambda path: path.suffix.casefold() in {".sgy", ".segy"},
        preferred=("cube.sgy", "cube.segy"),
    )
    owt = find_file(
        lambda path: path.suffix.casefold() == ".csv" and "owt" in path.stem.casefold(),
        preferred=("owt.csv",),
    )
    top = find_file(
        lambda path: path.suffix.casefold() in {".irap", ".txt"}
        and "top" in path.stem.casefold(),
        preferred=("top_.irap",),
    )
    bottom = find_file(
        lambda path: path.suffix.casefold() in {".irap", ".txt"}
        and "bot" in path.stem.casefold(),
        preferred=("bot_.irap",),
    )

    scenario_dirs = [
        path for path in dirs
        if "сценарии" in path.name.casefold() or "scenarios" in path.name.casefold()
    ]
    scenario_roots = sorted(scenario_dirs, key=lambda path: str(path).casefold())
    las_files = []
    if scenario_roots:
        for directory in scenario_roots:
            las_files.extend(path for path in files if path.suffix.casefold() == ".las" and directory in path.parents)
    else:
        las_files = [path for path in files if path.suffix.casefold() == ".las"]
    las_files = tuple(str(path) for path in sorted(set(las_files), key=lambda path: str(path).casefold()))

    inclinometry_dirs = sorted(
        (
            path for path in dirs
            if any(token in path.name.casefold() for token in ("инкл", "inkl", "incl"))
        ),
        key=lambda path: str(path).casefold(),
    )
    files_in_inclinometry_dirs = [
        path for path in files
        if any(directory in path.parents for directory in inclinometry_dirs)
        and not path.name.startswith(".")
    ]
    incl_candidates = [
        path for path in files_in_inclinometry_dirs
        if path.name.casefold().startswith("incl")
    ]
    # The notebook's project-wide *incl* fallback matches the token anywhere.
    if not incl_candidates:
        incl_candidates = [
            path for path in files
            if any(token in path.name.casefold() for token in ("incl", "инкл"))
        ]
    # A dedicated INCL/ИНКЛ directory containing a single file is unambiguous,
    # even if that file has a project-specific name without the word "incl".
    if not incl_candidates and len(files_in_inclinometry_dirs) == 1:
        incl_candidates = files_in_inclinometry_dirs
    incl_candidates = sorted(set(incl_candidates), key=lambda path: str(path).casefold())
    inclinometry = str(incl_candidates[0]) if incl_candidates else None

    if inclinometry:
        inclinometry_note = f"Найден файл: {inclinometry}"
    elif inclinometry_dirs:
        dir_names = ", ".join(str(path.relative_to(base)) for path in inclinometry_dirs[:3])
        sample_files = ", ".join(
            path.name for path in files_in_inclinometry_dirs[:5]
        ) or "файлов нет"
        inclinometry_note = (
            f"Найдены папки: {dir_names}; файлы внутри: {sample_files}. "
            "Не удалось однозначно определить файл инклинометрии."
        )
    else:
        inclinometry_note = (
            "Не найдена папка с INCL/ИНКЛ и файл, в имени которого есть 'incl'. "
            "Поиск выполнен по всему проекту, включая вложенные папки."
        )

    wavelet = find_file(
        lambda path: any(token in path.name.casefold() for token in ("wave", "ricker")),
    )

    return ProjectFiles(
        root=str(base),
        segy=segy,
        owt_csv=owt,
        top_surface=top,
        bottom_surface=bottom,
        las_files=las_files,
        wavelet=wavelet,
        inclinometry=inclinometry,
        inclinometry_note=inclinometry_note,
    )
