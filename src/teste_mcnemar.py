"""Teste de McNemar exato (bilateral) sobre resultados/previsoes_teste.csv."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

FINAL_MODELS: dict[str, str] = {
    "MLP-A-128": "MLP-A-128_aug_opt_preliminar",
    "MLP-B-128": "MLP-B-128_aug_opt_preliminar",
    "ResNet18-128": "ResNet18-128_preliminar",
    "VGG16-128": "VGG16-128_preliminar",
    "ResNet18-256": "ResNet18-256_preliminar",
    "VGG16-256": "VGG16-256_preliminar",
}

COMPARISONS: tuple[tuple[str, str], ...] = (
    ("MLP-A-128", "MLP-B-128"),
    ("MLP-A-128", "ResNet18-128"),
    ("ResNet18-128", "VGG16-128"),
    ("ResNet18-128", "ResNet18-256"),
    ("VGG16-128", "VGG16-256"),
    ("ResNet18-256", "VGG16-128"),
    ("ResNet18-256", "VGG16-256"),
)


@dataclass(frozen=True)
class McNemarResult:
    modelo_a: str
    modelo_b: str
    n_imagens: int
    acertos_a: int
    acertos_b: int
    so_a_acerta: int
    so_b_acerta: int
    p_mcnemar_exato: float
    significativo_5pct: bool


def load_test_predictions(
    csv_path: Path,
) -> dict[str, dict[str, tuple[str, str]]]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {csv_path}")

    by_run: dict[str, dict[str, tuple[str, str]]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {"nome_execucao", "caminho_relativo", "classe_real", "classe_prevista"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Colunas esperadas ausentes em {csv_path}: {required}")

        for row in reader:
            run_name = row["nome_execucao"]
            path = row["caminho_relativo"]
            by_run.setdefault(run_name, {})[path] = (
                row["classe_real"],
                row["classe_prevista"],
            )
    return by_run


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def compare_models(
    modelo_a: str,
    modelo_b: str,
    preds_by_run: dict[str, dict[str, tuple[str, str]]],
) -> McNemarResult:
    run_a = FINAL_MODELS[modelo_a]
    run_b = FINAL_MODELS[modelo_b]
    if run_a not in preds_by_run:
        raise KeyError(f"Execução '{run_a}' não encontrada nas previsões de teste.")
    if run_b not in preds_by_run:
        raise KeyError(f"Execução '{run_b}' não encontrada nas previsões de teste.")

    map_a = preds_by_run[run_a]
    map_b = preds_by_run[run_b]
    common_paths = sorted(set(map_a.keys()) & set(map_b.keys()))
    if len(common_paths) != len(map_a) or len(common_paths) != len(map_b):
        raise ValueError(
            f"Conjuntos de imagens desalinhados entre {modelo_a} ({len(map_a)}) e {modelo_b} ({len(map_b)})."
        )

    acertos_a = 0
    acertos_b = 0
    so_a = 0
    so_b = 0

    for path in common_paths:
        real_a, pred_a = map_a[path]
        real_b, pred_b = map_b[path]
        if real_a != real_b:
            raise ValueError(f"Rótulo real divergente para '{path}': '{real_a}' vs '{real_b}'.")

        ok_a = pred_a == real_a
        ok_b = pred_b == real_b
        if ok_a:
            acertos_a += 1
        if ok_b:
            acertos_b += 1
        if ok_a and not ok_b:
            so_a += 1
        elif ok_b and not ok_a:
            so_b += 1

    p_val = exact_mcnemar_p(so_a, so_b)
    return McNemarResult(
        modelo_a=modelo_a,
        modelo_b=modelo_b,
        n_imagens=len(common_paths),
        acertos_a=acertos_a,
        acertos_b=acertos_b,
        so_a_acerta=so_a,
        so_b_acerta=so_b,
        p_mcnemar_exato=p_val,
        significativo_5pct=p_val < 0.05,
    )


def save_results(results: list[McNemarResult], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "modelo_a",
        "modelo_b",
        "n_imagens",
        "acertos_a",
        "acertos_b",
        "so_a_acerta",
        "so_b_acerta",
        "p_mcnemar_exato",
        "significativo_5pct",
    ]
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(
                {
                    "modelo_a": r.modelo_a,
                    "modelo_b": r.modelo_b,
                    "n_imagens": r.n_imagens,
                    "acertos_a": r.acertos_a,
                    "acertos_b": r.acertos_b,
                    "so_a_acerta": r.so_a_acerta,
                    "so_b_acerta": r.so_b_acerta,
                    "p_mcnemar_exato": f"{r.p_mcnemar_exato:.6f}",
                    "significativo_5pct": r.significativo_5pct,
                }
            )


def print_results(results: list[McNemarResult]) -> None:
    print("=== Teste de McNemar Exato (Conjunto de Teste) ===")
    header = (
        f"{'Modelo A':<14} {'Modelo B':<14} {'N':>5} "
        f"{'Acertos A':>9} {'Acertos B':>9} {'Só A':>6} {'Só B':>6} "
        f"{'p-valor':>10} {'Sig. 5%':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        sig = "Sim" if r.significativo_5pct else "Não"
        print(
            f"{r.modelo_a:<14} {r.modelo_b:<14} {r.n_imagens:>5} "
            f"{r.acertos_a:>9} {r.acertos_b:>9} {r.so_a_acerta:>6} {r.so_b_acerta:>6} "
            f"{r.p_mcnemar_exato:>10.6f} {sig:>8}"
        )


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    preds_csv = project_root / "resultados" / "previsoes_teste.csv"
    output_csv = project_root / "resultados" / "teste" / "teste_mcnemar.csv"

    preds_by_run = load_test_predictions(preds_csv)
    results = [compare_models(a, b, preds_by_run) for a, b in COMPARISONS]
    save_results(results, output_csv)
    print_results(results)
    print(f"\nResultados salvos em: {output_csv.relative_to(project_root).as_posix()}")


if __name__ == "__main__":
    main()
