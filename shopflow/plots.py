from pathlib import Path
import matplotlib
# Grafik dosyası üretmek için masaüstü pencere açılması gerekmez.
# Agg arka ucu, test ve arka plan çalışmasında PNG dosyası üretebilir.
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay

plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titleweight': 'bold', 'figure.dpi': 140})
COLORS = ['#7477e8', '#17a99a', '#f4b14d']

def workflow_plots(workflow):
    # Tek bir tamamlanmış çalışmanın üç modelini çizer. Girdisi mevcut sonuçlardır.
    folder = workflow.folder/'plots'
    folder.mkdir(exist_ok=True)
    frame = pd.DataFrame(workflow.results)
    if frame.empty: return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    names = frame.algorithm.str.replace(' ', '\n')
    axes[0].bar(names, frame.f1, color=COLORS)
    # Çubukların üzerindeki çizgiler, bootstrap ile bulunan F1 aralığını gösterir.
    axes[0].errorbar(np.arange(3), frame.f1,
                    yerr=[frame.f1-frame.f1_ci_low, frame.f1_ci_high-frame.f1],
                    fmt='none', ecolor='#22223b', capsize=4)
    axes[0].set(title='Purchase-class F1 (95% bootstrap CI)', ylim=(0, 1))
    axes[1].bar(names, frame.runtime_seconds, color=COLORS)
    axes[1].set(title='Fit + prediction time', ylabel='Seconds')
    fig.tight_layout()
    fig.savefig(folder/'comparison.png', bbox_inches='tight')
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, row in zip(axes, workflow.results):
        # Matris düzeni: [[TN, FP], [FN, TP]]. Satırlar gerçek, sütunlar tahmin sınıfıdır.
        matrix = np.array([[row['tn'], row['fp']], [row['fn'], row['tp']]])
        ConfusionMatrixDisplay(matrix, display_labels=['No purchase', 'Purchase']).plot(ax=ax, colorbar=False, cmap='Blues')
        ax.set_title(row['algorithm'])
    fig.tight_layout()
    fig.savefig(folder/'confusion_matrices.png', bbox_inches='tight')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, values in workflow.probabilities.items():
        # Precision-recall eğrisi, eşik değiştikçe iki ölçümün nasıl değiştiğini gösterir.
        PrecisionRecallDisplay.from_predictions(workflow.test.Revenue, values, name=name, ax=ax)
    ax.set_title('Precision-recall curves on untouched hold-out')
    fig.tight_layout()
    fig.savefig(folder/'precision_recall.png', bbox_inches='tight')
    plt.close(fig)

def benchmark_plots(frame, folder):
    # Birden fazla koşulun bulunduğu deney tablosundan ölçeklenme ve duyarlılık grafikleri.
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # Veri boyutunu karşılaştırırken eşiği ve aykırı değer seçimini sabit tutarız.
    fixed = frame[(frame.threshold == .5) & ~frame.remove_outliers]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for color, (name, rows) in zip(COLORS, fixed.groupby('algorithm', sort=False)):
        rows = rows.sort_values('fraction')
        axes[0].plot(rows.fraction*100, rows.runtime_seconds, 'o-', label=name, color=color)
        axes[1].plot(rows.fraction*100, rows.f1, 'o-', label=name, color=color)
    axes[0].set(title='Scalability: fit + prediction', xlabel='Training set used (%)', ylabel='Seconds')
    axes[1].set(title='Quality by training size', xlabel='Training set used (%)', ylabel='Purchase-class F1', ylim=(0,1))
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder/'scalability.png', bbox_inches='tight')
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    # Eşik ve aykırı değer etkisini incelerken de veri boyutunu %100'e sabitleriz.
    full = frame[frame.fraction == 1]
    for color, (name, rows) in zip(COLORS, full[~full.remove_outliers].groupby('algorithm', sort=False)):
        rows = rows.sort_values('threshold')
        axes[0].plot(rows.threshold, rows.f1, 'o-', color=color, label=name)
    axes[0].set(title='Threshold sensitivity', xlabel='Decision threshold', ylabel='Purchase-class F1', ylim=(0,1))
    axes[0].legend(fontsize=8)
    pivot = full[full.threshold == .5].pivot(index='algorithm', columns='remove_outliers', values='f1')
    pivot = pivot.rename(columns={False:'Keep all training rows',True:'Exclude duration tail'})
    pivot.plot.bar(ax=axes[1], color=['#7477e8','#17a99a'], rot=15)
    axes[1].set(title='Outlier ablation', ylabel='Purchase-class F1', xlabel='', ylim=(0,1))
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(folder/'sensitivity.png', bbox_inches='tight')
    plt.close(fig)
