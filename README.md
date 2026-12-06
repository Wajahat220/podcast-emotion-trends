# Podcast Emotion Trends

The app predicts one emotion per clip, displays five-minute trends and a clip timeline, and exports the predictions as CSV. Input requires a UTF-8 CSV with `start_s` in seconds and `transcript` text.

## Run locally

From this folder, install the dependencies and start Streamlit with Python 3.12.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app loads the public XLM-R encoder on first use and caches it in memory. The `emotion_head.pt` checkpoint is the original trained state dictionary from Member 1's experiments. The app loads its tensors onto CPU.

## Deploy and verify

Put this folder's contents in the GitHub repository root. Create a Streamlit Community Cloud app with `app.py` as the entry point and Python 3.12. Keep the course release, embeddings, private clips, and annotations in the private course workspace.

Test an unseen episode privately and capture the app screenshot for the report. For the public host benchmark, use a set of about 150 transcribed clips that you have permission to send to that host. Record the reported CPU analysis time and whether the model was cold or cached. The Colab model-only smoke test matched 12 of 12 cached labels and processed 150 held-out clips in 42.42 seconds. The hosted app benchmark measures the upload-to-results flow separately.
