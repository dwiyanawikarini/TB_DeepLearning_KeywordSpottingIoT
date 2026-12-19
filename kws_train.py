"""
Keyword Spotting (KWS) untuk IoT / TinyML
Model  : DS-CNN kecil, input MFCC 49x10
Dataset: Google Speech Commands v0.02 (10 kata kunci + _silence_ + _unknown_)
Output : model Keras, model TFLite int8, confusion matrix, log training, hasil JSON

Contoh pemakaian:
  python kws_train.py --data_dir speech_commands_v0.02 --out_dir run_baseline
  python kws_train.py --data_dir speech_commands_v0.02 --out_dir run_no_noise --no_noise
"""
import argparse, glob, json, os
import numpy as np
import tensorflow as tf

KEYWORDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
LABELS = ["_silence_", "_unknown_"] + KEYWORDS
SR, L = 16000, 16000
FRAME_LEN, FRAME_STEP, FFT_LEN = 640, 320, 1024      # 40 ms / 20 ms -> 49 frame
N_MEL = 40
AUTOTUNE = tf.data.AUTOTUNE


# ------------------------------------------------------------------ data list
def build_file_lists(data_dir, unk_ratio=1.0, sil_ratio=1.0, seed=0):
    rng = np.random.RandomState(seed)
    val = set(open(os.path.join(data_dir, "validation_list.txt")).read().split())
    test = set(open(os.path.join(data_dir, "testing_list.txt")).read().split())
    split = {"train": [], "val": [], "test": []}
    unknown = {"train": [], "val": [], "test": []}
    for word in sorted(os.listdir(data_dir)):
        wdir = os.path.join(data_dir, word)
        if not os.path.isdir(wdir) or word.startswith("_"):
            continue
        for f in sorted(glob.glob(os.path.join(wdir, "*.wav"))):
            rel = f"{word}/{os.path.basename(f)}"
            s = "val" if rel in val else "test" if rel in test else "train"
            if word in KEYWORDS:
                split[s].append((f, LABELS.index(word)))
            else:
                unknown[s].append((f, 1))
    for s in split:
        n_kw = len(split[s]) / len(KEYWORDS)           # rata-rata data per kata kunci
        n_unk = int(n_kw * unk_ratio)
        idx = rng.permutation(len(unknown[s]))[:n_unk]
        split[s] += [unknown[s][i] for i in idx]
        split[s] += [("__silence__", 0)] * int(n_kw * sil_ratio)
    return split


def load_noise(data_dir):
    files = glob.glob(os.path.join(data_dir, "_background_noise_", "*.wav"))
    arrs = []
    for f in files:
        a, _ = tf.audio.decode_wav(tf.io.read_file(f), desired_channels=1)
        arrs.append(tf.squeeze(a, -1))
    return tf.concat(arrs, 0)


# ------------------------------------------------------------------ features
def mfcc_features(wav, n_mfcc):
    stft = tf.signal.stft(wav, FRAME_LEN, FRAME_STEP, fft_length=FFT_LEN)
    power = tf.square(tf.abs(stft))
    mel_w = tf.signal.linear_to_mel_weight_matrix(N_MEL, FFT_LEN // 2 + 1, SR, 20.0, 4000.0)
    logmel = tf.math.log(tf.matmul(power, mel_w) + 1e-6)
    mf = tf.signal.mfccs_from_log_mel_spectrograms(logmel)[..., :n_mfcc]
    return mf[..., tf.newaxis]                              # (49, n_mfcc, 1)


def spec_augment(x, max_t=8, max_f=2):
    T, F = x.shape[0], x.shape[1]
    t = tf.random.uniform([], 0, max_t + 1, tf.int32)
    t0 = tf.random.uniform([], 0, T - max_t, tf.int32)
    f = tf.random.uniform([], 0, max_f + 1, tf.int32)
    f0 = tf.random.uniform([], 0, F - max_f, tf.int32)
    tm = tf.logical_or(tf.range(T) < t0, tf.range(T) >= t0 + t)
    fm = tf.logical_or(tf.range(F) < f0, tf.range(F) >= f0 + f)
    mask = tf.cast(tm[:, None] & fm[None, :], x.dtype)[..., None]
    return x * mask                                         # masking ke nilai 0 (= rata-rata)


def make_dataset(items, noise, args, training, batch=128):
    paths = tf.constant([p for p, _ in items])
    labels = tf.constant([l for _, l in items], tf.int32)
    ids = tf.range(len(items))
    ds = tf.data.Dataset.from_tensor_slices((paths, labels, ids))
    if training:
        ds = ds.shuffle(len(items), reshuffle_each_iteration=True)
    nlen = tf.shape(noise)[0]

    def fn(path, label, i):
        is_sil = tf.equal(path, "__silence__")
        wav = tf.cond(
            is_sil, lambda: tf.zeros([L]),
            lambda: tf.squeeze(tf.audio.decode_wav(
                tf.io.read_file(path), desired_channels=1, desired_samples=L)[0], -1))
        if training:
            if not args.no_shift:                           # time shift +-100 ms
                sh = tf.random.uniform([], -1600, 1601, tf.int32)
                wav = tf.slice(tf.pad(wav, [[1600, 1600]]), [1600 - sh], [L])
            # background noise. Kelas silence dibangkitkan dari derau, jadi derau tetap
            # dipakai untuk silence meskipun --no_noise (hanya noise pada kata yang dimatikan)
            st = tf.random.uniform([], 0, nlen - L, tf.int32)
            vol = tf.random.uniform([], 0, args.noise_vol)
            use = tf.cast(tf.random.uniform([]) < 0.8, tf.float32)
            if args.no_noise:
                use = tf.constant(0.0)
            vol = tf.where(is_sil, tf.random.uniform([], 0, 1.0), vol * use)
            wav = wav + vol * tf.slice(noise, [st], [L])
        else:                                               # evaluasi: silence deterministik
            seed = tf.stack([tf.cast(i, tf.int32), 42])
            r = tf.random.stateless_uniform([2], seed)
            st = tf.cast(r[0] * tf.cast(nlen - L, tf.float32), tf.int32)
            wav = tf.where(is_sil, r[1] * tf.slice(noise, [st], [L]), wav)
        wav = tf.clip_by_value(wav, -1.0, 1.0)
        x = mfcc_features(wav, args.n_mfcc)
        if training and not args.no_specaug:
            x = spec_augment(x)
        return x, label

    ds = ds.map(fn, num_parallel_calls=AUTOTUNE).batch(batch)
    return ds.prefetch(AUTOTUNE)


# ------------------------------------------------------------------ model
def ds_block(x, ch):
    L_ = tf.keras.layers
    x = L_.DepthwiseConv2D(3, padding="same", use_bias=False)(x)
    x = L_.ReLU()(L_.BatchNormalization()(x))
    x = L_.Conv2D(ch, 1, use_bias=False)(x)
    return L_.ReLU()(L_.BatchNormalization()(x))


def build_model(n_mfcc, ch, n_blocks, dropout, norm_layer):
    L_ = tf.keras.layers
    inp = tf.keras.Input((49, n_mfcc, 1))
    x = norm_layer(inp)
    x = L_.Conv2D(ch, (10, 4), strides=(2, 2), padding="same", use_bias=False)(x)
    x = L_.ReLU()(L_.BatchNormalization()(x))
    x = L_.Dropout(dropout)(x)
    for _ in range(n_blocks):
        x = ds_block(x, ch)
    x = L_.Dropout(dropout)(x)
    x = L_.GlobalAveragePooling2D()(x)
    out = L_.Dense(len(LABELS))(x)
    return tf.keras.Model(inp, out, name="ds_cnn_kws")


# ------------------------------------------------------------------ evaluasi
def plot_confusion(cm, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 6))
    cmn = cm / cm.sum(1, keepdims=True)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(LABELS))); ax.set_xticklabels(LABELS, rotation=60, ha="right")
    ax.set_yticks(range(len(LABELS))); ax.set_yticklabels(LABELS)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def plot_history(h, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(h["loss"], label="train"); ax[0].plot(h["val_loss"], label="val"); ax[0].set_title("Loss")
    ax[1].plot(h["accuracy"], label="train"); ax[1].plot(h["val_accuracy"], label="val"); ax[1].set_title("Akurasi")
    for a in ax:
        a.set_xlabel("Epoch"); a.legend(); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def to_tflite_int8(model, rep_ds, path):
    def rep():
        for x, _ in rep_ds.take(8):
            for i in range(x.shape[0]):
                yield [x[i:i + 1]]
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    blob = conv.convert()
    open(path, "wb").write(blob)
    return blob


def eval_tflite(blob, ds):
    it = tf.lite.Interpreter(model_content=blob)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    s, zp = inp["quantization"]
    y_true, y_pred = [], []
    for x, y in ds:
        for i in range(x.shape[0]):
            q = np.clip(np.round(x[i:i + 1].numpy() / s + zp), -128, 127).astype(np.int8)
            it.set_tensor(inp["index"], q)
            it.invoke()
            y_pred.append(int(np.argmax(it.get_tensor(out["index"]))))
            y_true.append(int(y[i]))
    return np.array(y_true), np.array(y_pred)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", default="run_baseline")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ch", type=int, default=64)
    ap.add_argument("--n_blocks", type=int, default=4)
    ap.add_argument("--n_mfcc", type=int, default=10)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--noise_vol", type=float, default=0.1)
    ap.add_argument("--no_noise", action="store_true")
    ap.add_argument("--no_shift", action="store_true")
    ap.add_argument("--no_specaug", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tf.keras.utils.set_random_seed(args.seed)

    split = build_file_lists(args.data_dir, seed=args.seed)
    noise = load_noise(args.data_dir)
    print({k: len(v) for k, v in split.items()})
    from collections import Counter
    for s_name, items in split.items():
        print(s_name, dict(Counter(LABELS[l] for _, l in items)))
    train_ds = make_dataset(split["train"], noise, args, True, args.batch)
    val_ds = make_dataset(split["val"], noise, args, False, args.batch)
    test_ds = make_dataset(split["test"], noise, args, False, args.batch)

    norm = tf.keras.layers.Normalization(axis=None)
    norm.adapt(train_ds.take(20).map(lambda x, y: x))
    model = build_model(args.n_mfcc, args.ch, args.n_blocks, args.dropout, norm)
    model.summary()

    steps = args.epochs * int(np.ceil(len(split["train"]) / args.batch))
    lr = tf.keras.optimizers.schedules.CosineDecay(args.lr, steps)
    model.compile(tf.keras.optimizers.Adam(lr),
                  tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["accuracy"])
    cb = [tf.keras.callbacks.ModelCheckpoint(
              os.path.join(args.out_dir, "best.keras"), monitor="val_accuracy",
              save_best_only=True),
          tf.keras.callbacks.CSVLogger(os.path.join(args.out_dir, "training_log.csv"))]
    hist = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=cb)
    plot_history(hist.history, os.path.join(args.out_dir, "history.png"))

    from sklearn.metrics import confusion_matrix, classification_report
    model = tf.keras.models.load_model(os.path.join(args.out_dir, "best.keras"))
    y_true = np.concatenate([y.numpy() for _, y in test_ds])
    y_pred = np.argmax(model.predict(test_ds), 1)
    acc32 = float((y_true == y_pred).mean())
    cm = confusion_matrix(y_true, y_pred, labels=range(len(LABELS)))
    plot_confusion(cm, os.path.join(args.out_dir, "confusion_matrix.png"))
    report = classification_report(y_true, y_pred, target_names=LABELS, output_dict=True,
                                   zero_division=0)

    blob = to_tflite_int8(model, train_ds, os.path.join(args.out_dir, "kws_int8.tflite"))
    yt8, yp8 = eval_tflite(blob, test_ds)
    acc8 = float((yt8 == yp8).mean())

    res = {"args": vars(args), "params": int(model.count_params()),
           "test_acc_float32": acc32, "test_acc_int8": acc8,
           "tflite_int8_bytes": len(blob), "report": report,
           "confusion_matrix": cm.tolist()}
    json.dump(res, open(os.path.join(args.out_dir, "results.json"), "w"), indent=2)
    print(f"Akurasi test float32={acc32:.4f}  int8={acc8:.4f}  ukuran TFLite={len(blob)/1024:.1f} KB")


if __name__ == "__main__":
    main()
