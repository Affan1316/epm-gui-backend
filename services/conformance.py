"""
Phase 4 — Declarative Conformance Checking

Implements:
- 80/20 stratified train-test split (prevents circular reasoning)
- C1: Initialisation Constraint (start in Course_view or Instructions)
- C2: Hub-and-Spoke Adherence (chain_ratio <= Q75 of TRAINING High Achievers)
- C4: Completion Constraint (end in Assignment, Feedback, or Course_view)
- Fitness = (C1 + C2 + C4) / 3
- Mann-Whitney U test for statistical validation
"""
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split


class ConformanceService:

    def run_conformance(self, compressed_log, results_df, random_state=42):
        """Execute the full Phase 4 pipeline."""

        median_grade = results_df['Final_grade'].median()
        results_df = results_df.copy()
        results_df['AchievingGroup'] = results_df['Final_grade'].apply(
            lambda g: 'High achiever' if g >= median_grade else 'Low achiever'
        )

        # 80/20 stratified split — prevents circular reasoning
        train_users, test_users, _, _ = train_test_split(
            results_df['user'], results_df['AchievingGroup'],
            test_size=0.2, random_state=random_state,
            stratify=results_df['AchievingGroup']
        )

        train_log = compressed_log[compressed_log['user'].isin(train_users)].copy()
        test_log = compressed_log[compressed_log['user'].isin(test_users)].copy()

        # Derive C2 threshold from TRAINING High Achievers only
        train_high_users = results_df[
            (results_df['user'].isin(train_users)) &
            (results_df['AchievingGroup'] == 'High achiever')
        ]['user']
        train_high = train_log[train_log['user'].isin(train_high_users)]

        def get_chain_ratio(trace):
            actions = trace.tolist()
            if len(actions) < 2:
                return 0.0
            chains = sum(
                1 for i in range(len(actions) - 1)
                if actions[i] != 'Course_view' and actions[i + 1] != 'Course_view'
            )
            return chains / len(actions)

        train_high_ratios = train_high.groupby('user')['Action'].apply(get_chain_ratio)
        c2_threshold = float(train_high_ratios.quantile(0.75))

        # Apply conformance to TEST set only
        def calculate_conformance(trace_df):
            actions = trace_df['Action'].tolist()
            if not actions:
                return pd.Series({'c1_start': 0, 'c2_hub': 0, 'c4_end': 0, 'fitness': 0})

            c1 = 1 if actions[0] in ['Course_view', 'Instructions'] else 0

            chain_count = sum(
                1 for i in range(len(actions) - 1)
                if actions[i] != 'Course_view' and actions[i + 1] != 'Course_view'
            )
            chain_ratio = chain_count / len(actions) if actions else 0
            c2 = 1 if chain_ratio <= c2_threshold else 0

            c4 = 1 if actions[-1] in ['Assignment', 'Feedback', 'Course_view'] else 0

            fitness = (c1 + c2 + c4) / 3.0
            return pd.Series({'c1_start': c1, 'c2_hub': c2, 'c4_end': c4, 'fitness': fitness})

        test_results = test_log.groupby('user').apply(calculate_conformance).reset_index()
        test_results = pd.merge(test_results, results_df, on='user')

        # Mann-Whitney U test
        high_f = test_results[test_results['AchievingGroup'] == 'High achiever']['fitness']
        low_f = test_results[test_results['AchievingGroup'] == 'Low achiever']['fitness']

        if len(high_f) > 0 and len(low_f) > 0:
            u_stat, p_value = stats.mannwhitneyu(high_f, low_f, alternative='greater')
        else:
            u_stat, p_value = 0, 1.0

        # Aggregate by group
        group_stats = test_results.groupby('AchievingGroup').agg({
            'c1_start': 'mean', 'c2_hub': 'mean', 'c4_end': 'mean', 'fitness': 'mean'
        }).round(4)

        return {
            'split': {
                'train_users': int(len(train_users)),
                'test_users': int(len(test_users)),
                'random_state': random_state,
            },
            'c2_threshold': round(c2_threshold, 4),
            'group_results': {
                group: {
                    'c1_start_pct': round(float(row['c1_start']) * 100, 1),
                    'c2_hub_pct': round(float(row['c2_hub']) * 100, 1),
                    'c4_end_pct': round(float(row['c4_end']) * 100, 1),
                    'fitness_pct': round(float(row['fitness']) * 100, 1),
                }
                for group, row in group_stats.iterrows()
            },
            'mann_whitney': {
                'u_statistic': float(u_stat),
                'p_value': round(float(p_value), 4),
                'significant': float(p_value) < 0.05,
            },
            'individual_results': [
                {
                    'user': row['user'],
                    'group': row['AchievingGroup'],
                    'c1': int(row['c1_start']),
                    'c2': int(row['c2_hub']),
                    'c4': int(row['c4_end']),
                    'fitness': round(float(row['fitness']), 4),
                }
                for _, row in test_results.iterrows()
            ],
            'conclusion': (
                'Conformance does NOT predict academic success'
                if float(p_value) >= 0.05
                else 'Conformance shows significant difference'
            ),
        }
