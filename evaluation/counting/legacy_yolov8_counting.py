# coding: utf-8
"""
SDXL 生成画像の「物体数 = N」判定精度を YOLOv8 で比較する評価スクリプト（外れ値除外版）
- 複数の数字（2〜9 など）× 複数クラスの精度を表示＆保存
- 各クラス×各数字の「対象クラスの平均検出個数」も表示＆保存
- 各数字ごとの検出個数分布を箱ひげ図で可視化（外れ値除外）
- 数字ごとのbaseとloraの比較箱ひげ図を作成
- 検出結果をCSVで保存して再利用可能に
"""

from pathlib import Path
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ultralytics import YOLO
import inflect
from typing import Dict, Tuple, Optional, List
import pickle

# ========= 設定（ここだけ変えればOK） =========
NUMBERS = [2, 3, 4, 5, 6, 7, 8, 9]  # 評価する物体数
#   ラベル, 画像ルート（この直下 or 1つ上に <token> がある想定）
RUNS = [
    (os.environ.get("YOLO_RUN_LABEL", "generated"), Path(os.environ.get("YOLO_IMAGE_ROOT", "outputs/generated"))),
]
RESULTS_DIR = Path(os.environ.get("YOLO_RESULTS_DIR", "outputs/counting/yolov8"))
TABLE_DIR = RESULTS_DIR / "lora"
DATA_DIR = RESULTS_DIR / "detection_data"  # 検出結果保存用
# ============================================

# 文字列⇔単数形処理
p = inflect.engine()

# YOLOv8 モデルロード
model = YOLO(os.environ.get("YOLO_MODEL", "yolov8x.pt"))
image_exts = {".jpg", ".jpeg", ".png", ".bmp"}

# クラス名 → YOLO クラスID の辞書（小文字化）
yolo_class_map = model.names
name_to_id = {v.lower(): k for k, v in yolo_class_map.items()}

def sanitize_filename(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)

def number_token(n: int) -> str:
    """2->'two', 4->'four' のように英単語トークンへ。"""
    return p.number_to_words(n).replace(" ", "-").lower()

def resolve_search_root(run_base_dir: Path, token: str) -> Optional[Path]:
    """
    RUNS で与えたディレクトリから、指定 token の画像が並ぶルートを推定して返す。
    """
    candidates = [run_base_dir.parent / token, run_base_dir / token, run_base_dir]
    for cand in candidates:
        if cand.exists():
            for d in cand.iterdir():
                if d.is_dir() and d.name.startswith(f"{token}_"):
                    return cand
    return None

def remove_outliers(data: List[int]) -> List[int]:
    """
    IQR法で外れ値を除去
    """
    if len(data) < 4:  # データが少ない場合はそのまま返す
        return data

    data_array = np.array(data)
    Q1 = np.percentile(data_array, 25)
    Q3 = np.percentile(data_array, 75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # 外れ値を除去
    filtered_data = [x for x in data if lower_bound <= x <= upper_bound]
    return filtered_data

def evaluate_accuracy_for_token_with_data(
    search_root: Path, token: str, expected_count: int
) -> Tuple[Dict[str, float], float, Dict[str, float], float, Dict[str, List[int]]]:
    """
    search_root 配下の '{token}_*' を走査して精度と平均検出個数、および検出個数リストを算出。
    """
    class_accuracies: Dict[str, float] = {}
    class_mean_counts: Dict[str, float] = {}
    class_detection_data: Dict[str, List[int]] = {}

    total_correct = 0
    total_count = 0
    sum_counts_all = 0.0

    for class_dir in sorted(search_root.glob(f"{token}_*")):
        if not class_dir.is_dir():
            continue

        if "_" not in class_dir.name:
            print(f"[WARN] 想定外のディレクトリ名 (スキップ): {class_dir.name}")
            continue

        class_name = class_dir.name.split("_", 1)[1]
        singular_name = p.singular_noun(class_name.lower()) or class_name.lower()
        yolo_cls_id = name_to_id.get(singular_name)
        if yolo_cls_id is None:
            print(f"[WARN] クラス '{class_name}' に対応するYOLO IDが見つかりません。スキップ: {class_dir}")
            continue

        correct = 0
        total = 0
        sum_counts_cls = 0.0
        detection_counts = []

        for image_path in class_dir.iterdir():
            if image_path.is_file() and image_path.suffix.lower() in image_exts:
                try:
                    r = model(str(image_path))[0]
                    matched = [box for box in r.boxes if int(box.cls.item()) == yolo_cls_id]
                    c = len(matched)
                    detection_counts.append(c)
                    sum_counts_cls += c
                    sum_counts_all += c

                    if c == expected_count:
                        correct += 1
                    total += 1
                    total_count += 1
                except Exception as e:
                    print(f"[ERR] 推論失敗: {image_path} - {e}")

        # 外れ値を除去
        detection_counts_clean = remove_outliers(detection_counts)

        class_accuracies[class_dir.name] = (correct / total) if total > 0 else 0.0
        class_mean_counts[class_dir.name] = (sum_counts_cls / total) if total > 0 else np.nan
        class_detection_data[class_dir.name] = detection_counts_clean  # 外れ値除去後のデータを保存
        total_correct += correct

    total_accuracy = (total_correct / total_count) if total_count > 0 else 0.0
    total_mean_count = (sum_counts_all / total_count) if total_count > 0 else np.nan
    return class_accuracies, total_accuracy, class_mean_counts, total_mean_count, class_detection_data

def save_detection_data(all_detection_data: Dict[str, Dict[str, Dict[str, List[int]]]], filepath: Path):
    """
    検出結果をCSVとpickleで保存
    """
    # CSVで保存（フラット化）
    csv_data = []
    for run_label, run_data in all_detection_data.items():
        for token, token_data in run_data.items():
            for class_name, detection_counts in token_data.items():
                for count in detection_counts:
                    csv_data.append({
                        'run_label': run_label,
                        'token': token,
                        'class_name': class_name,
                        'detection_count': count
                    })

    df = pd.DataFrame(csv_data)
    csv_path = filepath.parent / f"{filepath.stem}.csv"
    df.to_csv(csv_path, index=False)
    print(f"[Saved] 検出データ（CSV）: {csv_path}")

    # pickleでも保存（元の構造を保持）
    with open(filepath, 'wb') as f:
        pickle.dump(all_detection_data, f)
    print(f"[Saved] 検出データ（pickle）: {filepath}")

def load_detection_data(filepath: Path) -> Optional[Dict[str, Dict[str, Dict[str, List[int]]]]]:
    """
    保存された検出結果を読み込み
    """
    if filepath.exists():
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    return None

def create_comparison_boxplots(all_detection_data: Dict[str, Dict[str, Dict[str, List[int]]]], numbers: List[int]):
    """
    数字ごとにbaseとloraを比較する箱ひげ図を作成
    """
    n_numbers = len(numbers)
    if n_numbers <= 4:
        nrows, ncols = 2, 2
    elif n_numbers <= 6:
        nrows, ncols = 2, 3
    elif n_numbers <= 8:
        nrows, ncols = 2, 4
    else:
        nrows, ncols = 3, 3

    fig, axes = plt.subplots(nrows, ncols, figsize=(6*ncols, 5*nrows))
    if n_numbers == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for i, n in enumerate(numbers):
        token = number_token(n)
        ax = axes[i]

        # base（cococount）とlora（lora_four）のデータを分ける
        base_data = []
        lora_data = []
        base_labels = []
        lora_labels = []

        for run_label in all_detection_data:
            if token in all_detection_data[run_label]:
                for token_class, counts in all_detection_data[run_label][token].items():
                    if counts:
                        class_name = token_class.split("_", 1)[1] if "_" in token_class else token_class
                        if "cococount" in run_label.lower():
                            base_data.append(counts)
                            base_labels.append(f"Base_{class_name}")
                        elif "lora" in run_label.lower():
                            lora_data.append(counts)
                            lora_labels.append(f"LoRA_{class_name}")

        # データを結合
        plot_data = base_data + lora_data
        plot_labels = base_labels + lora_labels

        if plot_data:
            # 箱ひげ図を作成（外れ値なし）
            bp = ax.boxplot(plot_data, labels=plot_labels, patch_artist=True, showfliers=False)

            # 期待値の線を追加
            ax.axhline(y=n, color='red', linestyle='--', alpha=0.7, label=f'Expected: {n}')

            # 色分け（base: 青系、lora: オレンジ系）
            base_color = 'lightblue'
            lora_color = 'lightcoral'

            for j, patch in enumerate(bp['boxes']):
                if j < len(base_data):
                    patch.set_facecolor(base_color)
                else:
                    patch.set_facecolor(lora_color)
        else:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)

        ax.set_title(f'{n} objects ({token}): Base vs LoRA Comparison')
        ax.set_ylabel('Detection Count')
        ax.tick_params(axis='x', rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3)

    # 余ったサブプロットを非表示にする
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    plt.savefig(TABLE_DIR / 'base_vs_lora_comparison_boxplots.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_summary_boxplot(all_detection_data: Dict[str, Dict[str, Dict[str, List[int]]]], numbers: List[int]):
    """
    全体のbase vs lora比較を1つの図で表示
    """
    plt.figure(figsize=(16, 8))

    all_data = []
    all_labels = []
    positions = []
    pos = 1
    colors = []

    base_color = 'lightblue'
    lora_color = 'lightcoral'

    for n in numbers:
        token = number_token(n)

        # base（cococount）データ
        for run_label in all_detection_data:
            if token in all_detection_data[run_label] and "cococount" in run_label.lower():
                for token_class, counts in all_detection_data[run_label][token].items():
                    if counts:
                        class_name = token_class.split("_", 1)[1] if "_" in token_class else token_class
                        all_data.append(counts)
                        all_labels.append(f"{n}_Base_{class_name}")
                        positions.append(pos)
                        colors.append(base_color)
                        pos += 1

        # lora（lora_four）データ
        for run_label in all_detection_data:
            if token in all_detection_data[run_label] and "lora" in run_label.lower():
                for token_class, counts in all_detection_data[run_label][token].items():
                    if counts:
                        class_name = token_class.split("_", 1)[1] if "_" in token_class else token_class
                        all_data.append(counts)
                        all_labels.append(f"{n}_LoRA_{class_name}")
                        positions.append(pos)
                        colors.append(lora_color)
                        pos += 1

        pos += 1  # 数字間のスペース

    if all_data:
        bp = plt.boxplot(all_data, positions=positions, patch_artist=True, showfliers=False)

        # 色を適用
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)

        # 期待値の線を追加
        for n in numbers:
            # この数字に対応するポジションを探す
            start_pos = None
            end_pos = None

            for i, label in enumerate(all_labels):
                if label.startswith(f"{n}_"):
                    if start_pos is None:
                        start_pos = positions[i]
                    end_pos = positions[i]

            if start_pos is not None and end_pos is not None:
                plt.hlines(y=n, xmin=start_pos-0.4, xmax=end_pos+0.4,
                          colors='red', linestyles='--', alpha=0.7)

    plt.xticks(positions, all_labels, rotation=45, ha='right')
    plt.ylabel('Detection Count')
    plt.title('Base vs LoRA Detection Count Comparison (No Outliers)')
    plt.grid(True, alpha=0.3)

    # 凡例を追加
    import matplotlib.patches as mpatches
    base_patch = mpatches.Patch(color=base_color, label='Base (CocoCount)')
    lora_patch = mpatches.Patch(color=lora_color, label='LoRA (Four)')
    plt.legend(handles=[base_patch, lora_patch])

    plt.tight_layout()
    plt.savefig(TABLE_DIR / 'base_vs_lora_summary_boxplot.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_final_comparison_boxplot(all_detection_data: Dict[str, Dict[str, Dict[str, List[int]]]], numbers: List[int]):
    """
    物体数ごとに全クラスをまとめたbaseとloraの比較箱ひげ図を作成
    各数字につき、base（全クラス統合）とlora（全クラス統合）の2つのボックスのみ表示
    """
    n_numbers = len(numbers)
    if n_numbers <= 4:
        nrows, ncols = 2, 2
    elif n_numbers <= 6:
        nrows, ncols = 2, 3
    elif n_numbers <= 8:
        nrows, ncols = 2, 4
    else:
        nrows, ncols = 3, 3

    fig, axes = plt.subplots(nrows, ncols, figsize=(6*ncols, 5*nrows))
    if n_numbers == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for i, n in enumerate(numbers):
        token = number_token(n)
        ax = axes[i]

        # 全クラスをまとめたbase（cococount）とlora（lora_four）のデータ
        base_all_counts = []
        lora_all_counts = []

        for run_label in all_detection_data:
            if token in all_detection_data[run_label]:
                for token_class, counts in all_detection_data[run_label][token].items():
                    if counts:
                        if "cococount" in run_label.lower():
                            base_all_counts.extend(counts)  # 全クラスのデータを統合
                        elif "lora" in run_label.lower():
                            lora_all_counts.extend(counts)  # 全クラスのデータを統合

        plot_data = []
        plot_labels = []

        if base_all_counts:
            plot_data.append(base_all_counts)
            plot_labels.append("Base")

        if lora_all_counts:
            plot_data.append(lora_all_counts)
            plot_labels.append("LoRA")

        if plot_data:
            # 箱ひげ図を作成（外れ値なし）
            bp = ax.boxplot(plot_data, labels=plot_labels, patch_artist=True, showfliers=False)

            # 期待値の線を追加
            ax.axhline(y=n, color='red', linestyle='--', alpha=0.7, label=f'Expected: {n}')

            # 色分け（base: 青系、lora: オレンジ系）
            base_color = 'lightblue'
            lora_color = 'lightcoral'

            for j, patch in enumerate(bp['boxes']):
                if plot_labels[j] == "Base":
                    patch.set_facecolor(base_color)
                else:
                    patch.set_facecolor(lora_color)
        else:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)

        ax.set_title(f'{n} objects ({token}): Base vs LoRA (All Classes)')
        ax.set_ylabel('Detection Count')
        ax.legend()
        ax.grid(True, alpha=0.3)

    # 余ったサブプロットを非表示にする
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    plt.savefig(TABLE_DIR / 'final_base_vs_lora_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_final_summary_boxplot(all_detection_data: Dict[str, Dict[str, Dict[str, List[int]]]], numbers: List[int]):
    """
    全体の物体数別base vs lora比較を1つの図で表示（全クラス統合版）
    """
    plt.figure(figsize=(14, 8))

    all_data = []
    all_labels = []
    positions = []
    colors = []
    pos = 1

    base_color = 'lightblue'
    lora_color = 'lightcoral'

    for n in numbers:
        token = number_token(n)

        # 全クラスをまとめたbase（cococount）データ
        base_all_counts = []
        for run_label in all_detection_data:
            if token in all_detection_data[run_label] and "cococount" in run_label.lower():
                for token_class, counts in all_detection_data[run_label][token].items():
                    if counts:
                        base_all_counts.extend(counts)

        if base_all_counts:
            all_data.append(base_all_counts)
            all_labels.append(f"{n}_Base")
            positions.append(pos)
            colors.append(base_color)
            pos += 1

        # 全クラスをまとめたlora（lora_four）データ
        lora_all_counts = []
        for run_label in all_detection_data:
            if token in all_detection_data[run_label] and "lora" in run_label.lower():
                for token_class, counts in all_detection_data[run_label][token].items():
                    if counts:
                        lora_all_counts.extend(counts)

        if lora_all_counts:
            all_data.append(lora_all_counts)
            all_labels.append(f"{n}_LoRA")
            positions.append(pos)
            colors.append(lora_color)
            pos += 1

        pos += 1  # 数字間のスペース

    if all_data:
        bp = plt.boxplot(all_data, positions=positions, patch_artist=True, showfliers=False)

        # 色を適用
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)

        # 期待値の線を追加
        for n in numbers:
            # この数字に対応するポジションを探す
            start_pos = None
            end_pos = None

            for i, label in enumerate(all_labels):
                if label.startswith(f"{n}_"):
                    if start_pos is None:
                        start_pos = positions[i]
                    end_pos = positions[i]

            if start_pos is not None and end_pos is not None:
                plt.hlines(y=n, xmin=start_pos-0.4, xmax=end_pos+0.4,
                          colors='red', linestyles='--', alpha=0.7)

    plt.xticks(positions, all_labels, rotation=45, ha='right')
    plt.ylabel('Detection Count')
    plt.title('Base vs LoRA Detection Count Comparison (All Classes Combined)')
    plt.grid(True, alpha=0.3)

    # 凡例を追加
    import matplotlib.patches as mpatches
    base_patch = mpatches.Patch(color=base_color, label='Base (CocoCount)')
    lora_patch = mpatches.Patch(color=lora_color, label='LoRA (Four)')
    plt.legend(handles=[base_patch, lora_patch])

    plt.tight_layout()
    plt.savefig(TABLE_DIR / 'final_base_vs_lora_summary.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 保存されたデータがあるかチェック
    data_filepath = DATA_DIR / "detection_data.pkl"
    all_detection_data = load_detection_data(data_filepath)

    if all_detection_data is None:
        print("=== YOLOv8による検出を実行中... ===")

        # 収集器
        all_results_acc: Dict[str, Dict[str, Dict[str, float]]] = {}
        all_results_mean: Dict[str, Dict[str, Dict[str, float]]] = {}
        all_detection_data: Dict[str, Dict[str, Dict[str, List[int]]]] = {}
        total_acc_by_run: Dict[str, Dict[str, float]] = {}
        total_mean_by_run: Dict[str, Dict[str, float]] = {}

        # ===== 各Run × 各数字を評価 =====
        for series_label, run_base in RUNS:
            all_results_acc[series_label] = {}
            all_results_mean[series_label] = {}
            all_detection_data[series_label] = {}
            total_acc_by_run[series_label] = {}
            total_mean_by_run[series_label] = {}

            for n in NUMBERS:
                token = number_token(n)
                search_root = resolve_search_root(run_base, token)
                if search_root is None:
                    print(f"[WARN] 画像が見つかりません: run='{series_label}' token='{token}' base='{run_base}'")
                    all_results_acc[series_label][token] = {}
                    all_results_mean[series_label][token] = {}
                    all_detection_data[series_label][token] = {}
                    total_acc_by_run[series_label][token] = 0.0
                    total_mean_by_run[series_label][token] = np.nan
                    continue

                # 検出個数データも含めて評価
                class_accs, total_acc, class_means, total_mean, detection_data = evaluate_accuracy_for_token_with_data(search_root, token, n)
                all_results_acc[series_label][token] = class_accs
                all_results_mean[series_label][token] = class_means
                all_detection_data[series_label][token] = detection_data
                total_acc_by_run[series_label][token] = total_acc
                total_mean_by_run[series_label][token] = total_mean

        # 検出データを保存
        save_detection_data(all_detection_data, data_filepath)

        # CSV保存
        cols = [number_token(n) for n in NUMBERS]
        total_acc_df = pd.DataFrame.from_dict(total_acc_by_run, orient="index")
        total_acc_df = total_acc_df[cols]
        out_total_acc = TABLE_DIR / "total_accuracy_by_number_no_outliers.csv"
        total_acc_df.to_csv(out_total_acc, float_format="%.6f")
        print(f"[Saved] {out_total_acc}")

        total_mean_df = pd.DataFrame.from_dict(total_mean_by_run, orient="index")
        total_mean_df = total_mean_df[cols]
        out_total_mean = TABLE_DIR / "total_mean_count_by_number_no_outliers.csv"
        total_mean_df.to_csv(out_total_mean, float_format="%.6f")
        print(f"[Saved] {out_total_mean}")
    else:
        print("=== 保存されたデータを使用します ===")

    # ===== 箱ひげ図作成 =====
    print("\n=== 箱ひげ図を作成中... ===")
    create_comparison_boxplots(all_detection_data, NUMBERS)
    create_summary_boxplot(all_detection_data, NUMBERS)

    print(f"\n[Saved] 比較箱ひげ図: {TABLE_DIR}/base_vs_lora_comparison_boxplots.png")
    print(f"[Saved] 統合比較箱ひげ図: {TABLE_DIR}/base_vs_lora_summary_boxplot.png")

    # ===== 最終版箱ひげ図作成 =====
    print("\n=== 最終版箱ひげ図を作成中... ===")
    create_final_comparison_boxplot(all_detection_data, NUMBERS)
    create_final_summary_boxplot(all_detection_data, NUMBERS)

    print(f"\n[Saved] 最終比較箱ひげ図: {TABLE_DIR}/final_base_vs_lora_comparison.png")
    print(f"[Saved] 最終統合箱ひげ図: {TABLE_DIR}/final_base_vs_lora_summary.png")

if __name__ == "__main__":
    main()
