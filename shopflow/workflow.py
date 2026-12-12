"""Pure data-science tools. This module never contacts an LLM."""
import json
import time
import uuid
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from .config import ROOT, Settings, STAGES
from .data import load_data, clean_split, subset_train, build_features, detect_outliers
from .metrics import estimators, measured_fit, quality, bootstrap_f1, paired_tests
from .storage import EventLog, write_json

class Workflow:
    def __init__(self, settings=None, folder=None):
        self.settings = (settings or Settings()).validate()
        self.folder = Path(folder or ROOT/'artifacts'/'runs'/
                           (datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]))
        self.folder.mkdir(parents=True, exist_ok=True)
        self.log = EventLog(self.folder)
        self.reports = {}
        self.completed = []
        self.approved_plan = False
        self.outlier_decision = None
        self.status = 'awaiting_plan_approval'
        self.error = None
        self.probabilities = {}
        self.models = {}
        self.results = []
        self.save()

    def save(self):
        write_json(self.folder/'state.json', {'settings': self.settings.to_dict(), 'reports': self.reports,
                   'completed': self.completed, 'approved_plan': self.approved_plan,
                   'outlier_decision': self.outlier_decision, 'status': self.status, 'error': self.error})

    def approve_plan(self):
        self.approved_plan = True
        self.status = 'ready'
        self.log.emit('user_approval', decision='approve_plan', settings=self.settings.to_dict())
        self.save()

    def decide_outliers(self, remove):
        if 'outliers' not in self.completed: raise ValueError('Run outlier detection first.')
        self.outlier_decision = 'remove' if remove else 'keep'
        self.settings.remove_outliers = bool(remove)
        self.status = 'ready'
        self.log.emit('user_approval', decision=self.outlier_decision,
                      affected_rows=self.reports['outliers']['outliers_found'])
        self.save()

    @property
    def next_stage(self):
        return STAGES[len(self.completed)] if len(self.completed) < len(STAGES) else None

    def execute(self, stage):
        if not self.approved_plan: raise PermissionError('The user must approve the plan.')
        if stage != self.next_stage: raise ValueError(f'Expected {self.next_stage}; got {stage}.')
        if stage == 'algorithms' and self.outlier_decision is None:
            raise PermissionError('The user must decide whether to exclude detected outliers.')
        self.status = 'running:'+stage
        self.save()
        self.log.emit('tool_started', stage, settings=self.settings.to_dict())
        start = time.perf_counter()
        try:
            report = getattr(self, '_'+stage)()
            report['tool_seconds'] = time.perf_counter()-start
            self.reports[stage] = report
            self.completed.append(stage)
            self.status = ('awaiting_outlier_approval' if stage == 'outliers' else
                           'finished' if stage == 'evaluation' else 'ready')
            write_json(self.folder/f'{stage}_report.json', report)
            self.log.emit('tool_report', stage, report=report)
            self.error = None
            self.save()
            return report
        except Exception as exc:
            self.error = f'{type(exc).__name__}: {exc}'
            self.status = 'error'
            self.log.emit('tool_error', stage, error=self.error)
            self.save()
            raise

    def _transform(self):
        self.frame, report = load_data(self.settings.data_path)
        return report

    def _filter(self):
        train, self.test, report = clean_split(self.frame, self.settings)
        self.full_train = train
        self.train = subset_train(train, self.settings.fraction, self.settings.seed)
        report['selected_training_rows'] = len(self.train)
        report['training_fraction'] = self.settings.fraction
        pd.DataFrame({'row_id': self.full_train.index, 'split': 'train'}).to_csv(self.folder/'train_ids.csv', index=False)
        pd.DataFrame({'row_id': self.test.index, 'split': 'test'}).to_csv(self.folder/'test_ids.csv', index=False)
        return report

    def _features(self):
        self.X_train, self.X_test, self.preprocessor, report = build_features(self.train, self.test)
        return report

    def _outliers(self):
        self.outlier_mask, report = detect_outliers(self.train, self.settings.outlier_quantile)
        pd.DataFrame({'row_id': self.train.index[self.outlier_mask]}).to_csv(self.folder/'outlier_ids.csv', index=False)
        return report

    def _algorithms(self):
        fit_train = self.train.loc[~self.outlier_mask] if self.settings.remove_outliers else self.train
        refit_start = time.perf_counter()
        # Refit after approved exclusions so excluded rows cannot affect preprocessing.
        self.X_train, self.X_test, self.preprocessor, self.refit_report = build_features(fit_train, self.test)
        refit_seconds = time.perf_counter()-refit_start
        self.probabilities, self.models, rows = {}, {}, []
        y_train = fit_train.Revenue.to_numpy()
        for name, model in estimators(self.settings).items():
            probabilities, timings = measured_fit(model, self.X_train, y_train, self.X_test)
            self.probabilities[name] = probabilities
            self.models[name] = model
            row = {'algorithm': name, **timings, 'train_rows': len(fit_train),
                   'test_rows': len(self.test), 'parameters': model.get_params()}
            rows.append(row)
            self.log.emit('model_completed', 'algorithms', report=row)
        self.model_timings = rows
        joblib.dump({'models': self.models, 'preprocessor': self.preprocessor,
                     'settings': self.settings.to_dict()}, self.folder/'trained_models.joblib')
        prediction_frame = pd.DataFrame({'row_id': self.test.index, 'actual': self.test.Revenue.to_numpy(),
                                         **self.probabilities})
        prediction_frame.to_csv(self.folder/'predictions.csv', index=False)
        return {'models': rows, 'excluded_training_rows': len(self.train)-len(fit_train),
                'preprocessor_refit_seconds': refit_seconds, 'test_untouched': True}

    def _evaluation(self):
        self.results = []
        y = self.test.Revenue.to_numpy()
        for row in self.model_timings:
            name = row['algorithm']
            ci = bootstrap_f1(y, self.probabilities[name], self.settings.threshold, self.settings.seed)
            self.results.append({k: v for k, v in row.items() if k != 'parameters'} |
                quality(y, self.probabilities[name], self.settings.threshold) |
                {'f1_ci_low': ci[0], 'f1_ci_high': ci[1], 'threshold': self.settings.threshold,
                 'fraction': self.settings.fraction, 'remove_outliers': self.settings.remove_outliers})
        self.significance = paired_tests(y, self.probabilities, self.settings.threshold)
        pd.DataFrame(self.results).to_csv(self.folder/'metrics.csv', index=False)
        pd.DataFrame(self.significance).to_csv(self.folder/'significance.csv', index=False)
        majority_accuracy = float((y == 0).mean())
        return {'metrics': self.results, 'paired_mcnemar_holm': self.significance,
                'majority_baseline_accuracy': majority_accuracy,
                'best_observed_f1': max(self.results, key=lambda x: x['f1'])['algorithm'],
                'caution': 'Hold-out comparisons are descriptive; do not select a deployment threshold on test labels.'}

    def rerun(self, threshold=None, tree_depth=None, fraction=None):
        if not self.completed: raise ValueError('Run a workflow first.')
        earliest = 4
        if threshold is not None: self.settings.threshold = float(threshold)
        if tree_depth is not None: self.settings.tree_depth = int(tree_depth)
        if fraction is not None and fraction != self.settings.fraction:
            self.settings.fraction = float(fraction)
            self.train = subset_train(self.full_train, self.settings.fraction, self.settings.seed)
            earliest = 2
            self.outlier_decision = None
        self.settings.validate()
        # Last two agents rerun even for a threshold-only request, as in the assignment example.
        self.completed = STAGES[:earliest]
        self.reports = {k: v for k, v in self.reports.items() if k in self.completed}
        self.status = 'awaiting_plan_approval'
        self.approved_plan = False
        self.log.emit('rerun_requested', settings=self.settings.to_dict(), resume_stage=self.next_stage)
        self.save()
