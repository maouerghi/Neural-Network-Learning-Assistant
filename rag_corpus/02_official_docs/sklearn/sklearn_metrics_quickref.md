# scikit-learn metrics – Quick Ref (F1 + Confusion Matrix)

## F1
API: sklearn.metrics.f1_score(y_true, y_pred, average=..., zero_division=...)  
- average='macro': mean of per-class F1 (no class weighting)
- average='weighted': weighted by support (handles imbalance but favors majority)
- average='micro': global counts TP/FP/FN
- average=None: returns per-class F1

## classification_report
API: sklearn.metrics.classification_report(..., target_names=..., output_dict=True)
- output_dict=True to build a pandas table
- zero_division to control undefined metrics

## Confusion Matrix
API: sklearn.metrics.confusion_matrix(..., labels=..., normalize=...)
- normalize='true': normalize rows (per-true-class)
- normalize='pred': normalize cols (per-predicted-class)
- normalize='all': normalize overall

## Visualization
Use ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=...)
