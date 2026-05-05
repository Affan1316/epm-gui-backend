"""
Phase 5 — Performance and Organisational Analysis

Implements:
- Temporal bottleneck analysis (Instructions → Assignment gap)
- Demographic slicing by Employment and Origin
- Daily engagement timeline by AchievingGroup
"""
import pandas as pd


class PerformanceService:

    def temporal_analysis(self, extended_log):
        """Analyze temporal bottlenecks between Instructions and Assignment."""
        results = []
        for user, group in extended_log.groupby('user'):
            instructions = group[group['Action'] == 'Instructions']['timecreated']
            assignments = group[group['Action'] == 'Assignment']['timecreated']

            if len(instructions) > 0 and len(assignments) > 0:
                gap_days = (assignments.min() - instructions.min()).total_seconds() / 86400
                results.append({
                    'user': user,
                    'group': group['AchievingGroup'].iloc[0],
                    'gap_days': round(gap_days, 1),
                })

        df_gaps = pd.DataFrame(results)
        summary = {}
        if not df_gaps.empty:
            for grp, gdf in df_gaps.groupby('group'):
                summary[grp] = {
                    'mean_gap_days': round(float(gdf['gap_days'].mean()), 1),
                    'median_gap_days': round(float(gdf['gap_days'].median()), 1),
                    'std_gap_days': round(float(gdf['gap_days'].std()), 1),
                    'n_students': int(len(gdf)),
                }

        return {'individual_gaps': results, 'group_summary': summary}

    def demographic_analysis(self, compressed_log):
        """Analyze engagement volume by demographic group."""
        results = {}
        for dimension in ['Employment', 'Origin']:
            if dimension not in compressed_log.columns:
                continue
            dim_stats = []
            for val, gdf in compressed_log.groupby(dimension):
                n_students = gdf['user'].nunique()
                n_events = len(gdf)
                dim_stats.append({
                    'group': str(val),
                    'n_students': int(n_students),
                    'total_events': int(n_events),
                    'avg_events': round(n_events / n_students, 1) if n_students > 0 else 0,
                })
            results[dimension] = dim_stats
        return results

    def engagement_timeline(self, extended_log):
        """Daily engagement timeline by AchievingGroup."""
        df = extended_log.copy()
        df['date'] = df['timecreated'].dt.date
        timeline = []
        for grp, gdf in df.groupby('AchievingGroup'):
            daily = gdf.groupby('date').size().reset_index(name='events')
            daily['date'] = daily['date'].astype(str)
            timeline.append({'group': grp, 'daily_events': daily.to_dict('records')})
        return timeline
