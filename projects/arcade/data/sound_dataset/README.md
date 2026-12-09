# Sound dataset

One folder per animal, `.wav` files named `<speaker>_<anything>.wav`:

```
cat/youssef_001.wav   dog/sara_17.wav   ...
```
Record them with `make collect-audio SPEAKER=yourname`, then train with `make train-audio`.
Use human imitations (not real animal recordings). Aim for 10+ clips per animal and 2+ speakers.
