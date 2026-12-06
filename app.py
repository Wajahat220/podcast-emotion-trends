"""Streamlit app for podcast clip emotion predictions."""

from hashlib import sha256
from pathlib import Path
from time import perf_counter

import altair as alt
import streamlit as st

from emotion_model import load_model, predict_emotions
from episode_csv import build_results, read_episode_csv


BUNDLE_DIR = Path(__file__).resolve().parent
EMOTION_COLORS = {
    'sad': '#476db5', 'happy': '#bd730b', 'disgust': '#718526', 'surprise': '#b15087',
    'fear': '#655ca9', 'anger': '#ce504c', 'contempt': '#915943', 'sarcastic': '#267a90',
    'neutral': '#64748b', 'excited': '#d26424', 'sympathetic': '#a55f71', 'hopeful': '#16836c',
}

PAGE_HEADER = '''
<style>
    [data-testid="stMainBlockContainer"] {
        max-width: 1180px;
        padding-top: 4.5rem;
    }
    .podcast-hero {
        padding: clamp(2rem, 6vw, 3.5rem) clamp(1rem, 5vw, 3rem);
        text-align: center;
        border: 1px solid #294458;
        border-radius: 1.25rem;
        background: radial-gradient(ellipse at 85% 0%, #225856, transparent 65%), #12263a;
    }
    .podcast-hero h1 {
        color: #f4fafb;
        margin: 0;
        padding: 0;
        font-size: clamp(2rem, 5vw, 3.3rem);
        line-height: 1.08;
        letter-spacing: -0.04em;
    }
    .podcast-hero p {
        color: #c5dae1;
        max-width: 32rem;
        margin: .8rem auto 0;
        font-size: 1.03rem;
    }
    .st-key-episode_upload button[kind="primary"] {
        background-color: #216b62;
        border-color: #216b62;
    }
    .st-key-episode_upload button[kind="primary"]:hover {
        background-color: #19574f;
        border-color: #19574f;
    }
</style>
<header class="podcast-hero">
    <h1>Podcast Emotion Trends</h1>
    <p>Explore how emotions change throughout an Urdu podcast episode.</p>
</header>
'''


@st.cache_resource(show_spinner=False)
def get_model():
    return load_model(BUNDLE_DIR)


def show_results(results, timeline, trends, elapsed, filename):
    st.subheader('Episode analysis')
    clip_metric, bin_metric, time_metric = st.columns(3)
    clip_metric.metric('Clips analyzed', f'{len(results):,}', border=True)
    bin_metric.metric('Five-minute bins', trends['bin_minute'].nunique(), border=True)
    time_metric.metric('CPU processing time', f'{elapsed:.2f} s', border=True)

    observed = sorted(timeline['emotion'].unique())
    palette = alt.Scale(domain=observed, range=[EMOTION_COLORS[emotion] for emotion in observed])

    with st.container(border=True):
        st.subheader('Five-minute emotion trends')
        larger_chart = st.toggle('Larger chart', key='large_emotion_trend')
        st.altair_chart(
            alt.Chart(trends).mark_line(strokeWidth=2.4, point=alt.OverlayMarkDef(size=42)).encode(
                x=alt.X('bin_minute:Q', title='Bin start (minutes)', axis=alt.Axis(tickMinStep=5)),
                y=alt.Y('share_pct:Q', title='Share of clips (%)', scale=alt.Scale(domain=[0, 100])),
                color=alt.Color(
                    'emotion:N', title='Emotion', scale=palette,
                    legend=alt.Legend(
                        orient='right', labelLimit=130, labelFontSize=11,
                        rowPadding=2, symbolSize=85,
                    ),
                ),
                tooltip=[
                    alt.Tooltip('emotion:N', title='Emotion'),
                    alt.Tooltip('bin_minute:Q', title='Bin start (min)'),
                    alt.Tooltip('share_pct:Q', title='Share (%)', format='.1f'),
                ],
            ).properties(height=480 if larger_chart else 300),
            width='stretch',
        )

    with st.container(border=True):
        st.subheader('Per-clip emotion timeline')
        st.altair_chart(
            alt.Chart(timeline).mark_circle(size=58, opacity=0.82).encode(
                x=alt.X('start_minute:Q', title='Clip start (minutes)'),
                y=alt.Y('emotion:N', title=None, sort=observed),
                color=alt.Color('emotion:N', scale=palette, legend=None),
                tooltip=[
                    alt.Tooltip('clip:Q', title='Clip'),
                    alt.Tooltip('start_minute:Q', title='Start (min)', format='.2f'),
                    alt.Tooltip('emotion:N', title='Emotion'),
                ],
            ).properties(height=max(175, len(observed) * 23)),
            width='stretch',
        )

    with st.container(border=True):
        st.subheader('Clip predictions')
        st.download_button(
            'Download predictions CSV', results.to_csv(index=False).encode('utf-8-sig'),
            file_name=f'{Path(filename).stem}_predictions.csv', mime='text/csv', on_click='ignore',
        )
        st.dataframe(
            results, hide_index=True, height=340,
            column_config={
                'start_s': st.column_config.NumberColumn('Start (s)', format='%.2f'),
                'transcript': st.column_config.TextColumn('Transcript', width='large'),
                'predicted_emotion': st.column_config.TextColumn('Predicted emotion'),
            },
        )


def main():
    st.set_page_config(page_title='Podcast Emotion Trends', page_icon='🎙️', layout='wide')
    st.html(PAGE_HEADER)
    with st.container(key='episode_upload', border=True):
        st.subheader('Analyze an episode')
        st.markdown('Upload a CSV with `start_s` in seconds and one `transcript` per clip.')
        upload = st.file_uploader('Episode CSV', type=['csv'], label_visibility='collapsed')
        if upload is None:
            st.session_state.pop('episode_result', None)
            return

        contents = upload.getvalue()
        file_id = sha256(contents).hexdigest()
        saved = st.session_state.get('episode_result')
        if saved is not None and saved[0] != file_id:
            st.session_state.pop('episode_result')
            saved = None

        try:
            parse_started = perf_counter()
            episode = read_episode_csv(contents)
            parse_seconds = perf_counter() - parse_started
        except ValueError as exc:
            st.error(str(exc))
            return

        status, action = st.columns([2, 1], vertical_alignment='center')
        status.caption(f'{len(episode):,} clips ready')
        if action.button('Predict emotions', type='primary', width='stretch'):
            started = perf_counter()
            progress = st.progress(0, text='Loading the emotion model…')
            try:
                model = get_model()

                def update_progress(done, total):
                    progress.progress(done / total, text=f'Predicted {done:,} of {total:,} clips')

                predictions = predict_emotions(model, episode['transcript'].tolist(), update_progress)
                results, timeline, trends = build_results(episode, predictions)
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                progress.empty()
                st.error(f'Prediction failed: {exc}')
                return
            progress.empty()
            elapsed = perf_counter() - started + parse_seconds
            saved = file_id, results, timeline, trends, elapsed
            st.session_state['episode_result'] = saved

    if saved is not None:
        show_results(*saved[1:], upload.name)


if __name__ == '__main__':
    main()
