"""Streamlit-дашборд: прогноз энергопотребления завода на 15 минут вперёд.

Запуск (из корня репозитория):  streamlit run app.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from steel_forecast import TEST_START, build_features, load_bundle, load_clean_data

st.set_page_config(page_title="Steel Energy Forecast", page_icon="⚡", layout="wide")
sns.set_style("whitegrid")

DOW_NAMES = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]


# --------------------------------------------------------------------------- загрузка
@st.cache_resource
def get_bundle():
    return load_bundle()


@st.cache_data
def get_data():
    return load_clean_data()


@st.cache_data
def get_features_and_predictions():
    """Признаки по всему году (только из прошлого) и прогноз модели на каждый шаг."""
    bundle = get_bundle()
    feat = build_features(get_data(), bundle["lags"])
    pred = pd.Series(bundle["model"].predict(feat[bundle["features"]]), index=feat.index, name="pred")
    return feat, pred


try:
    bundle = get_bundle()
    raw = get_data()
    feat, pred = get_features_and_predictions()
except Exception as e:  # noqa: BLE001
    st.error(f"Не удалось загрузить модель или данные: {e}\n\n"
             "Нужны `models/hgb_forecast.joblib` (создаётся ноутбуком, раздел 10.3) и `data/Steel_industry_data.csv`.")
    st.stop()

model, features = bundle["model"], bundle["features"]
naive = feat["y_lag1"]


def metrics(y_true, y_pred):
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "R²": r2_score(y_true, y_pred)}


# --------------------------------------------------------------------------- шапка и сайдбар
st.title("⚡ Прогноз энергопотребления металлургического завода")
st.markdown("Модель предсказывает `Usage_kWh` на **следующие 15 минут** по прошлым значениям и календарю "
            "(HistGradientBoosting в `Pipeline`).")

with st.sidebar:
    st.header("О модели")
    st.markdown(
        "- **Постановка:** прогноз на 15 минут вперёд (только прошлое + календарь)\n"
        "- **Признаки:** лаги нагрузки (15 мин … неделя), скользящее среднее/std по прошлому, "
        "время суток (sin/cos), выходной, день недели, лаги реактивной мощности\n"
        "- **Обучение:** 08.01–31.10.2018\n"
        "- **Тест (модель его не видела):** 01.11–31.12.2018")
    st.caption("Даты до 01.11 — «внутривыборочные»: модель на них обучалась, ошибка там занижена.")

tab_eda, tab_fc, tab_q = st.tabs(["📊 Данные", "🎯 Прогноз", "🧪 Качество и признаки"])

# --------------------------------------------------------------------------- вкладка 1: данные
with tab_eda:
    st.header("Разведочный анализ")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Суточный профиль: будни и выходные")
        fig, ax = plt.subplots(figsize=(8, 4))
        for w, label in [(0, "Будни"), (1, "Выходные")]:
            raw[raw["is_weekend"] == w].groupby("hour")["y"].mean().plot(ax=ax, marker="o", label=label)
        ax.set_xlabel("Час суток"); ax.set_ylabel("Средний Usage_kWh"); ax.legend()
        st.pyplot(fig); plt.close(fig)
    with c2:
        st.subheader("Средняя нагрузка по месяцам")
        monthly = raw.groupby(raw["date"].dt.month)["y"].mean()
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(monthly.index, monthly.values, color="steelblue")
        ax.set_xlabel("Месяц 2018"); ax.set_ylabel("Средний Usage_kWh"); ax.set_xticks(range(1, 13))
        st.pyplot(fig); plt.close(fig)
    st.info("Видны суточный цикл (подъём утром, провал около 12:00), разница будни/выходные и сезонные просадки. "
            "Один год данных — годовую сезонность модель выучить не может.")

# --------------------------------------------------------------------------- вкладка 2: прогноз
with tab_fc:
    st.header("Прогноз на выбранный момент")
    st.markdown("Признаки берутся из **реальной истории** выбранного момента (только то, что было известно до него). "
                "Выберите дату и время — модель предскажет потребление на этот 15-минутный шаг.")

    d_min, d_max = feat.index.min().date(), pd.Timestamp("2018-12-31").date()
    col_d, col_t = st.columns([1, 2])
    day = col_d.date_input("Дата", value=pd.Timestamp("2018-11-14").date(), min_value=d_min, max_value=d_max)
    slots = [f"{h:02d}:{m:02d}" for h in range(24) for m in (0, 15, 30, 45)]
    slot = col_t.select_slider("Время", options=slots, value="09:00")
    ts = pd.Timestamp(f"{day} {slot}")

    if ts not in feat.index:
        st.warning("Для этого момента нет полной истории (нужна неделя данных до него).")
    else:
        if ts < TEST_START:
            st.warning("На этом периоде модель обучалась: ошибка занижена. Для честной оценки выберите дату с 01.11.2018.")
        y_true, y_pred, y_naive = feat.loc[ts, "y"], pred.loc[ts], naive.loc[ts]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Прогноз модели, кВт·ч", f"{y_pred:.1f}")
        m2.metric("Факт, кВт·ч", f"{y_true:.1f}", f"ошибка модели {y_pred - y_true:+.1f}", delta_color="off")
        m3.metric("Naive (как 15 мин назад)", f"{y_naive:.1f}", f"ошибка {y_naive - y_true:+.1f}", delta_color="off")
        m4.metric("День недели", DOW_NAMES[int(feat.loc[ts, "dow"])])

        if y_pred > 80:
            st.warning("⚠️ Ожидается высокая нагрузка. Модель обычно **занижает** пики (см. вкладку «Качество»).")
        elif y_pred < 10:
            st.info("🌙 Низкая нагрузка: завод в режиме ожидания.")

        # ---- весь день: факт, модель, naive
        st.subheader(f"Весь день {day:%d.%m.%Y}: прогноз на каждый шаг")
        mask = feat.index.normalize() == pd.Timestamp(day)
        d_idx = feat.index[mask]
        fig, ax = plt.subplots(figsize=(12, 3.8))
        ax.plot(d_idx, feat.loc[d_idx, "y"], label="факт", color="steelblue", lw=2)
        ax.plot(d_idx, pred.loc[d_idx], "--", label="модель", color="darkorange")
        ax.plot(d_idx, naive.loc[d_idx], ":", label="naive y[t-1]", color="gray")
        ax.axvline(ts, color="red", alpha=0.4); ax.set_ylabel("Usage_kWh"); ax.legend()
        st.pyplot(fig); plt.close(fig)
        dm, dn = metrics(feat.loc[d_idx, "y"], pred.loc[d_idx]), metrics(feat.loc[d_idx, "y"], naive.loc[d_idx])
        st.caption(f"За день: MAE модели {dm['MAE']:.2f} | MAE naive {dn['MAE']:.2f} кВт·ч")

        # ---- what-if: правка признаков
        with st.expander("🔧 Что если изменить входные признаки (what-if)"):
            st.markdown("Отредактируйте значения признаков выбранного момента и посмотрите, как изменится прогноз. "
                        "Значения не проверяются на физическую совместимость (например, `y_roll_mean_4` и лаги) — это учебный инструмент.")
            row = feat.loc[[ts], features].copy()
            edited = st.data_editor(row.T.rename(columns={ts: "значение"}), width="stretch", height=420)
            new_x = edited["значение"].to_frame().T.astype(float)[features]
            new_x["dow"] = new_x["dow"].round().clip(0, 6)
            new_pred = float(model.predict(new_x)[0])
            st.success(f"Прогноз с изменёнными признаками: **{new_pred:.1f} кВт·ч** "
                       f"(исходный {y_pred:.1f}, разница {new_pred - y_pred:+.1f})")

# --------------------------------------------------------------------------- вкладка 3: качество
with tab_q:
    st.header("Качество на отложенном тесте (01.11–31.12.2018)")
    test_mask = feat.index >= TEST_START
    yt, pt, nt = feat.loc[test_mask, "y"], pred[test_mask], naive[test_mask]
    mm, mn = metrics(yt, pt), metrics(yt, nt)
    st.table(pd.DataFrame({"Модель": mm, "Naive y[t-1]": mn}).T.round(3))
    st.caption("Метрики считаются здесь по тем же данным и модели, что и в ноутбуке (раздел 10). "
               "Для выбора модели использовалась кросс-валидация на dev (`TimeSeriesSplit`).")

    st.subheader("Ошибка по часам суток")
    err = pd.DataFrame({"модель": (yt - pt).abs(), "naive": (yt - nt).abs()})
    by_hour = err.groupby(err.index.hour).mean()
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.bar(by_hour.index - 0.2, by_hour["модель"], width=0.4, label="модель")
    ax.bar(by_hour.index + 0.2, by_hour["naive"], width=0.4, label="naive")
    ax.set_xlabel("Час суток"); ax.set_ylabel("MAE, кВт·ч"); ax.legend()
    st.pyplot(fig); plt.close(fig)

    peaks = yt > 100
    st.warning(f"**Пики > 100 кВт·ч:** {int(peaks.sum())} случаев, MAE модели {err.loc[peaks, 'модель'].mean():.1f} "
               f"при среднем прогнозе {pt[peaks].mean():.0f} и факте {yt[peaks].mean():.0f}. "
               "Модель воспроизводит суточный профиль, но высоту пиков **занижает**.")

    st.subheader("Важность признаков (permutation importance)")
    st.caption("Насколько растёт MAE на тесте, если перемешать признак. Считается по реальной модели, не «заглушка».")

    @st.cache_data
    def perm_importance():
        X = feat.loc[test_mask, features]
        y = feat.loc[test_mask, "y"]
        idx = np.random.RandomState(42).choice(len(X), size=min(2000, len(X)), replace=False)
        r = permutation_importance(model, X.iloc[idx], y.iloc[idx], scoring="neg_mean_absolute_error",
                                   n_repeats=5, random_state=42, n_jobs=1)
        return pd.DataFrame({"feature": features, "importance": r.importances_mean,
                             "std": r.importances_std}).sort_values("importance", ascending=False)

    imp = perm_importance().head(10)
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.barplot(data=imp, x="importance", y="feature", color="teal", ax=ax)
    ax.set_xlabel("Прирост MAE при перемешивании, кВт·ч")
    st.pyplot(fig); plt.close(fig)
    st.info("Доминирует значение 15 минут назад (`y_lag1`), затем `y_lag2` и время суток (`tod_cos`, `tod_sin`). "
            "Недельный лаг и `is_weekend` дают меньший, но заметный вклад: они помогают на резких сменах режима.")
