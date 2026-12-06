"""CSV validation and chart data for the podcast emotion app."""

import csv
from io import StringIO

import numpy as np
import pandas as pd


def read_episode_csv(contents):
    try:
        text = contents.decode('utf-8-sig')
        header = next(csv.reader(StringIO(text), strict=True))
    except (UnicodeDecodeError, csv.Error, StopIteration) as exc:
        raise ValueError('Upload a readable UTF-8 CSV with a header row.') from exc

    columns = [name.strip().casefold() for name in header]
    missing = [name for name in ('start_s', 'transcript') if name not in columns]
    if missing:
        raise ValueError(f'Missing required columns: {", ".join(missing)}.')
    if len(columns) != len(set(columns)) or '' in columns:
        raise ValueError('Every CSV column must have a unique, nonblank name.')

    try:
        reader = csv.reader(StringIO(text), strict=True)
        next(reader)
        records = [row for row in reader if row]
    except csv.Error as exc:
        raise ValueError('The CSV contains malformed quoting or separators.') from exc
    if not records:
        raise ValueError('The CSV has no clips. Include at least one data row.')
    if any(len(row) != len(header) for row in records):
        raise ValueError('Every data row must have the same number of fields as the header.')

    episode = pd.DataFrame(records, columns=columns)
    starts = pd.to_numeric(episode['start_s'].str.strip(), errors='coerce')
    invalid_time = ~np.isfinite(starts.to_numpy(dtype=float)) | starts.lt(0)
    if invalid_time.any():
        rows = ', '.join(map(str, np.flatnonzero(invalid_time)[:5] + 1))
        raise ValueError(f'start_s must be a nonnegative number of seconds. Check data rows {rows}.')

    transcripts = episode['transcript'].str.strip()
    invalid_text = transcripts.eq('') | transcripts.str.fullmatch(r'[?؟�\s]+')
    if invalid_text.any():
        rows = ', '.join(map(str, np.flatnonzero(invalid_text)[:5] + 1))
        raise ValueError(f'transcript is empty or a placeholder in data rows {rows}.')

    return episode.assign(start_s=starts, transcript=transcripts)


def build_results(episode, predictions):
    results = episode.assign(predicted_emotion=predictions)
    timeline = pd.DataFrame({
        'clip': np.arange(len(results)) + 1,
        'start_minute': results['start_s'] / 60,
        'emotion': results['predicted_emotion'],
    })
    bins = (results['start_s'] // 300) * 5
    counts = pd.crosstab(bins, results['predicted_emotion'])
    shares = counts.div(counts.sum(axis=1), axis=0).mul(100)
    trends = shares.rename_axis(index='bin_minute', columns='emotion').stack().rename('share_pct').reset_index()
    return results, timeline, trends
