"""
Phase 6 — Predictive Operational Support

Implements:
- Feature engineering from first 14 days ONLY (volume-based, not sequence-based)
- Random Forest Classifier (100 estimators)
- Leave-One-Out Cross-Validation (LOOCV)
- At-risk student roster generation
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import accuracy_score, precision_score, recall_score


class PredictionService:

    def train_early_warning(self, extended_log, results_df, n_days=14):
        """Build and validate the early warning system using first N days only."""

        # Get each student's first event timestamp
        first_events = extended_log.groupby('user')['timecreated'].min().reset_index()
        first_events.columns = ['user', 'first_event']

        df = pd.merge(extended_log, first_events, on='user')
        df['days_since_start'] = (df['timecreated'] - df['first_event']).dt.total_seconds() / 86400

        # Filter to first N days
        early = df[df['days_since_start'] <= n_days].copy()

        # Feature engineering — volume-based features ONLY
        # Thesis: "sequence-based features hold no predictive power"
        features = early.groupby('user').agg(
            total_events=('Action', 'size'),
            course_view_count=('Action', lambda x: (x == 'Course_view').sum()),
            active_days=('timecreated', lambda x: x.dt.date.nunique()),
            group_work_count=('Action', lambda x: (x == 'Group_work').sum()),
            assignment_count=('Action', lambda x: (x == 'Assignment').sum()),
            instructions_count=('Action', lambda x: (x == 'Instructions').sum()),
            distinct_activities=('Action', 'nunique'),
        ).reset_index()

        # Merge with results
        median_grade = results_df['Final_grade'].median()
        results_cp = results_df.copy()
        results_cp['AchievingGroup'] = results_cp['Final_grade'].apply(
            lambda g: 'High achiever' if g >= median_grade else 'Low achiever'
        )

        features = pd.merge(features, results_cp[['user', 'AchievingGroup']], on='user')

        feature_cols = [
            'total_events', 'course_view_count', 'active_days',
            'group_work_count', 'assignment_count', 'instructions_count',
            'distinct_activities',
        ]

        X = features[feature_cols].values
        y = (features['AchievingGroup'] == 'Low achiever').astype(int).values  # 1 = at-risk

        # LOOCV with Random Forest
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        loo = LeaveOneOut()
        y_pred = cross_val_predict(clf, X, y, cv=loo)

        accuracy = accuracy_score(y, y_pred)
        precision = precision_score(y, y_pred, zero_division=0)
        recall = recall_score(y, y_pred, zero_division=0)

        # Train final model on all data for feature importances
        clf.fit(X, y)
        importances = dict(zip(
            feature_cols,
            [round(float(x), 4) for x in clf.feature_importances_]
        ))

        # At-risk roster
        at_risk_mask = y_pred == 1
        roster = []
        for i, (_, row) in enumerate(features.iterrows()):
            roster.append({
                'user': row['user'],
                'actual_group': row['AchievingGroup'],
                'predicted': 'At-Risk' if at_risk_mask[i] else 'On-Track',
                'correct': bool(y[i] == y_pred[i]),
                'total_events': int(row['total_events']),
                'active_days': int(row['active_days']),
            })

        return {
            'window_days': n_days,
            'n_students': int(len(features)),
            'model': 'Random Forest (100 estimators)',
            'validation': 'Leave-One-Out Cross-Validation',
            'metrics': {
                'accuracy': round(accuracy * 100, 1),
                'precision_at_risk': round(precision * 100, 1),
                'recall_at_risk': round(recall * 100, 1),
            },
            'feature_importances': importances,
            'roster': roster,
            'at_risk_count': int(at_risk_mask.sum()),
            'on_track_count': int((~at_risk_mask).sum()),
        }
