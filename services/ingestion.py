"""
Phase 1 — Event Log Formulation and Pre-Processing

Implements the exact methodology from the thesis:
1. Load the three Excel files (Events, Demographics, Results)
2. Sort events by [user, timecreated] — CRITICAL for DFG, RLE, and conformance
3. Left-join Demographics and Results (preserves all traces)
4. fillna('Unknown') for Employment (avoids None conflation)
5. Derive AchievingGroup using median split
6. Apply Run-Length Encoding (RLE) to compress consecutive duplicates
"""
import pandas as pd


class IngestionService:

    def __init__(self):
        self.raw_log = None
        self.demographics = None
        self.results = None
        self.extended_log = None
        self.compressed_log = None
        self.median_grade = None

    def load_and_process(self, events_path, demographics_path, results_path):
        """Execute the full Phase 1 pipeline. Returns compression stats dict."""

        # Step 1: Load raw data
        self.raw_log = pd.read_excel(events_path)
        self.demographics = pd.read_excel(demographics_path)
        self.results = pd.read_excel(results_path)

        # Step 2: Sort by [user, timecreated]
        # Thesis: "Failure to sort corrupts: (a) the DFG, (b) the RLE, (c) all conformance rules"
        self.raw_log['timecreated'] = pd.to_datetime(self.raw_log['timecreated'])
        self.raw_log = self.raw_log.sort_values(by=['user', 'timecreated']).reset_index(drop=True)

        # Step 3: Left joins — must be LEFT to avoid losing traces
        # Thesis: "fillna('Unknown') creates a clean, semantically distinct label"
        self.demographics['Employment'] = self.demographics['Employment'].fillna('Unknown')

        self.extended_log = pd.merge(self.raw_log, self.demographics, on='user', how='left')
        self.extended_log = pd.merge(
            self.extended_log,
            self.results[['user', 'Final_grade']],
            on='user', how='left'
        )

        # Step 4: AchievingGroup derivation — median split
        self.median_grade = self.extended_log['Final_grade'].median()
        self.extended_log['AchievingGroup'] = self.extended_log['Final_grade'].apply(
            lambda g: 'High achiever' if g >= self.median_grade else 'Low achiever'
        )

        # Step 5: Run-Length Encoding (RLE)
        # Thesis: "removes consecutive duplicate activities within each case"
        self.extended_log['prev_activity'] = self.extended_log.groupby('user')['Action'].shift(1)
        self.compressed_log = self.extended_log[
            self.extended_log['Action'] != self.extended_log['prev_activity']
        ].copy()
        self.compressed_log = self.compressed_log.drop(columns=['prev_activity'])
        self.extended_log = self.extended_log.drop(columns=['prev_activity'])

        # Compute compression stats
        raw_count = len(self.raw_log)
        compressed_count = len(self.compressed_log)
        n_cases = self.raw_log['user'].nunique()

        return {
            'total_events_raw': int(raw_count),
            'total_events_compressed': int(compressed_count),
            'reduction_pct': round((1 - compressed_count / raw_count) * 100, 1),
            'n_cases': int(n_cases),
            'n_activities': int(self.raw_log['Action'].nunique()),
            'activities': sorted(self.raw_log['Action'].unique().tolist()),
            'avg_trace_raw': round(raw_count / n_cases, 2),
            'avg_trace_compressed': round(compressed_count / n_cases, 2),
            'median_grade': round(float(self.median_grade), 2),
            'high_achievers': int((self.results['Final_grade'] >= self.median_grade).sum()),
            'low_achievers': int((self.results['Final_grade'] < self.median_grade).sum()),
        }
