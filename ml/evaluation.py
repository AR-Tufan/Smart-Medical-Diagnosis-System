import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_fscore_support
import seaborn as sns
import os
import numpy as np

OUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'static', 'images')
os.makedirs(OUT_DIR, exist_ok=True)


def plot_confusion(y_true, y_pred, name='confusion'):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    path = os.path.join(OUT_DIR, f'{name}.png')
    plt.savefig(path)
    plt.close()
    return path


def plot_roc(y_true, y_score, name='roc'):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver operating characteristic')
    plt.legend(loc='lower right')
    path = os.path.join(OUT_DIR, f'{name}.png')
    plt.savefig(path)
    plt.close()
    return path
