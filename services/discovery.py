"""
Phases 2 & 3 — Exploratory Analysis and Process Discovery

Implements:
- Basic log metrics (cases, events, activities, start/end activities)
- Variant analysis (unique traces, prefix analysis)
- DFG construction with 85% cumulative volume edge filtering
- Segmented discovery with 1.5% relative frequency threshold
  (prevents volume artifact bias identified in thesis)
"""
import pandas as pd


class DiscoveryService:

    def get_basic_metrics(self, compressed_log):
        """Phase 2.1 — Basic log characterization."""
        n_cases = compressed_log['user'].nunique()
        n_events = len(compressed_log)
        n_activities = compressed_log['Action'].nunique()

        starts = compressed_log.groupby('user')['Action'].first().value_counts()
        ends = compressed_log.groupby('user')['Action'].last().value_counts()

        durations = compressed_log.groupby('user')['timecreated'].agg(['min', 'max'])
        durations['duration_days'] = (durations['max'] - durations['min']).dt.total_seconds() / 86400

        return {
            'n_cases': int(n_cases),
            'n_events': int(n_events),
            'n_activities': int(n_activities),
            'avg_trace_length': round(n_events / n_cases, 2),
            'avg_duration_days': round(float(durations['duration_days'].mean()), 1),
            'start_activities': {k: int(v) for k, v in starts.items()},
            'end_activities': {k: int(v) for k, v in ends.items()},
            'activity_frequencies': {k: int(v) for k, v in compressed_log['Action'].value_counts().items()},
        }

    def get_variant_analysis(self, compressed_log):
        """Phase 2.2 — Trace variant analysis."""
        variants = compressed_log.groupby('user')['Action'].apply(lambda x: ' → '.join(x.tolist()))
        variant_counts = variants.value_counts()
        n_unique = len(variant_counts)
        n_total = len(variants)

        prefixes = compressed_log.groupby('user')['Action'].apply(lambda x: ' → '.join(x.head(5).tolist()))
        prefix_counts = prefixes.value_counts()

        return {
            'n_unique_variants': int(n_unique),
            'n_total_cases': int(n_total),
            'standardisation_pct': round((1 - n_unique / n_total) * 100, 1) if n_total > 0 else 0,
            'top_prefixes': [
                {'prefix': str(p), 'count': int(c), 'pct': round(c / n_total * 100, 1)}
                for p, c in prefix_counts.head(10).items()
            ],
        }

    def build_dfg(self, compressed_log, volume_threshold=0.85):
        """Phase 3.2 — Frequency-Filtered DFG.

        Thesis: "We retain all edges whose cumulative volume accounts
        for the top 85% of all transitions."
        """
        df = compressed_log.copy()
        df['next_activity'] = df.groupby('user')['Action'].shift(-1)
        transitions = df.dropna(subset=['next_activity'])

        trans_counts = transitions.groupby(
            ['Action', 'next_activity']
        ).size().reset_index(name='count')
        total_vol = trans_counts['count'].sum()

        trans_counts = trans_counts.sort_values('count', ascending=False)
        trans_counts['cumulative_pct'] = trans_counts['count'].cumsum() / total_vol

        all_edges = [
            {'source': r['Action'], 'target': r['next_activity'],
             'count': int(r['count']), 'pct': round(r['count'] / total_vol * 100, 2)}
            for _, r in trans_counts.iterrows()
        ]

        filtered = trans_counts[trans_counts['cumulative_pct'] <= volume_threshold]
        filtered_edges = [
            {'source': r['Action'], 'target': r['next_activity'],
             'count': int(r['count']), 'pct': round(r['count'] / total_vol * 100, 2)}
            for _, r in filtered.iterrows()
        ]

        node_freq = {k: int(v) for k, v in compressed_log['Action'].value_counts().items()}

        return {
            'total_edges_before': int(len(trans_counts)),
            'edges_retained': int(len(filtered)),
            'reduction_pct': round((1 - len(filtered) / len(trans_counts)) * 100, 1),
            'volume_retained_pct': round(volume_threshold * 100, 1),
            'all_edges': all_edges,
            'filtered_edges': filtered_edges,
            'node_frequencies': node_freq,
        }

    def segmented_discovery(self, compressed_log, min_pct_threshold=0.015):
        """Phase 3.3 — Segmented Discovery with RELATIVE frequency filtering.

        Thesis: "The comparison must use relative edge frequency, not absolute event counts."
        Thesis: "1.5% of each group's total transition volume"
        """
        def get_transitions(df_group):
            df_group = df_group.copy()
            df_group['next_activity'] = df_group.groupby('user')['Action'].shift(-1)
            trans = df_group.dropna(subset=['next_activity'])
            tc = trans.groupby(['Action', 'next_activity']).size().reset_index(name='count')
            tv = tc['count'].sum()
            tc['pct'] = tc['count'] / tv
            return tc, tv

        high_log = compressed_log[compressed_log['AchievingGroup'] == 'High achiever'].copy()
        low_log = compressed_log[compressed_log['AchievingGroup'] == 'Low achiever'].copy()

        high_trans, high_vol = get_transitions(high_log)
        low_trans, low_vol = get_transitions(low_log)

        high_f = high_trans[high_trans['pct'] >= min_pct_threshold]
        low_f = low_trans[low_trans['pct'] >= min_pct_threshold]

        high_edges = set(zip(high_f['Action'], high_f['next_activity']))
        low_edges = set(zip(low_f['Action'], low_f['next_activity']))

        shared = high_edges & low_edges
        unique_high = high_edges - low_edges
        unique_low = low_edges - high_edges

        def fmt_edges(df_filtered):
            return [
                {'source': r['Action'], 'target': r['next_activity'],
                 'count': int(r['count']), 'pct': round(r['pct'] * 100, 2)}
                for _, r in df_filtered.sort_values('pct', ascending=False).iterrows()
            ]

        return {
            'threshold_pct': min_pct_threshold * 100,
            'high_achievers': {
                'total_volume': int(high_vol),
                'n_students': int(high_log['user'].nunique()),
                'edges': fmt_edges(high_f),
            },
            'low_achievers': {
                'total_volume': int(low_vol),
                'n_students': int(low_log['user'].nunique()),
                'edges': fmt_edges(low_f),
            },
            'shared_edges': int(len(shared)),
            'unique_to_high': [{'source': s, 'target': t} for s, t in unique_high],
            'unique_to_low': [{'source': s, 'target': t} for s, t in unique_low],
        }
