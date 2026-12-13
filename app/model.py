import streamlit as st
import altair as alt
import pandas as pd
import os
import requests
import datetime
import joblib
import hopsworks
import numpy as np 
from dotenv import load_dotenv

st.set_page_config(
    page_title="Karachi air quality",
    page_icon="☁️",
    layout="wide"
)

# Streamlit Cloud secrets -> environment variables
try:
    for _key, _value in st.secrets.items():
        os.environ.setdefault(_key, str(_value))
except Exception:
    pass  # no secrets file (local run with .env)

@st.cache_resource
def load_all_models_and_metrics():
    """
    Connects to Hopsworks and downloads all 3 models, the scaler,
    and all their metrics.
    """
    with st.spinner("Connecting to Model Registry..."):
        try:
            load_dotenv()
            project = hopsworks.login(project=os.environ.get("HOPSWORKS_PROJECT_NAME"))
            mr = project.get_model_registry()
            
            model_names = ["ridge", "randomforest", "gradientboosting"]
            models = {}
            all_metrics = {}

            
            for name in model_names:
                model_full_name = f"aqi_predictor_{name.lower()}"
                try:
                    model_obj = max(mr.get_models(model_full_name), key=lambda x: x.version)
                    model_dir = model_obj.download()
                    
                    models[name] = joblib.load(os.path.join(model_dir, "model.pkl"))
                    all_metrics[name] = model_obj.training_metrics
                except Exception as e:
                    st.warning(f"Could not load model '{model_full_name}'. Skipping. Error: {e}")
            
            
            scaler_dir = max(mr.get_models("aqi_predictor_gradientboosting"), key=lambda x: x.version).download()
            scaler = joblib.load(os.path.join(scaler_dir, "scaler.pkl"))
            
            return models, scaler, all_metrics
        except Exception as e:
            st.error(f"Fatal error loading models: {e}")
            return None, None, None

@st.cache_data(ttl=3600)
def get_3_day_forecast_data(owm_api_key):
    """
    Fetches 72 hours of future pollutant and weather data from OpenWeather.
    """
    LAT = 24.8607
    LON = 67.0011
    
    try:
        pollution_url = (
            f"http://api.openweathermap.org/data/2.5/air_pollution/forecast"
            f"?lat={LAT}&lon={LON}&appid={owm_api_key}"
        )
        response_poll = requests.get(pollution_url)
        response_poll.raise_for_status()
        poll_data = response_poll.json()['list']

        weather_url = (
            f"http://api.openweathermap.org/data/2.5/forecast"
            f"?lat={LAT}&lon={LON}&appid={owm_api_key}&units=metric"
        )
        response_weather = requests.get(weather_url)
        response_weather.raise_for_status()
        weather_data_list = response_weather.json()['list']
        
        all_features = []
        display_data = []
        
        for i in range(72): 
            poll_forecast = poll_data[i]
            poll_dt = poll_forecast['dt']
            forecast_time = datetime.datetime.fromtimestamp(poll_dt, tz=datetime.timezone.utc)
            
            closest_weather = min(
                weather_data_list, 
                key=lambda x: abs(x['dt'] - poll_dt)
            )
            
            feature_row = [
                poll_forecast['components']['pm2_5'],
                poll_forecast['components']['pm10'],
                poll_forecast['components']['o3'],
                closest_weather['main']['temp'],
                forecast_time.hour,
                forecast_time.day
            ]
            all_features.append(feature_row)
            
            display_data.append({
                "Forecast Time": forecast_time, 
                "pm2_5": poll_forecast['components']['pm2_5'],
                "pm10": poll_forecast['components']['pm10'],
                "o3": poll_forecast['components']['o3'],
                "temp": closest_weather['main']['temp']
            })
            
        return all_features, pd.DataFrame(display_data)

    except Exception as e:
        st.error(f"Error fetching data from OpenWeather: {e}")
        return None, None



FEATURE_NAMES = ['pm2_5', 'pm10', 'o3', 'temp', 'hour_of_day', 'day_of_month']
MODEL_NAMES = {'gradientboosting': 'Gradient Boosting', 'randomforest': 'Random Forest', 'ridge': 'Ridge'}

# US AQI: upper limit, name, colour, text colour, advice
LEVELS = [
    (50, "Good", "#00B050", "#06210F", "Air is clean. Enjoy outdoor activities."),
    (100, "Moderate", "#FFD500", "#2B2400", "Fine for most people. Very sensitive people should take it easy."),
    (150, "Unhealthy for sensitive groups", "#FF8C1A", "#2E1500", "Children, elders and people with asthma should limit time outside."),
    (200, "Unhealthy", "#E5383B", "#FFFFFF", "Reduce outdoor exercise. Consider wearing a mask."),
    (300, "Very unhealthy", "#8F3F97", "#FFFFFF", "Avoid outdoor activity and keep windows closed."),
    (500, "Hazardous", "#7E0023", "#FFFFFF", "Stay indoors. Wear a well-fitted mask if you must go out."),
]


def level(aqi):
    return next((row for row in LEVELS if round(aqi) <= row[0]), LEVELS[-1])


st.markdown("""
<style>
.block-container {padding-top: 3rem; max-width: 1150px;}
.hero {border-radius: 20px; padding: 28px 32px; display: flex; flex-wrap: wrap; gap: 32px; align-items: center;}
.hero .num {font-size: 104px; font-weight: 800; line-height: 1;}
.hero .txt {flex: 1; min-width: 240px;}
.hero .cat {font-size: 30px; font-weight: 700;}
.scale {position: relative; display: flex; height: 12px; margin: 22px 0 4px;}
.scale span {display: block; height: 100%;}
.scale i {position: absolute; top: -6px; width: 6px; height: 24px; margin-left: -3px;
          background: #fff; border: 2px solid #111; border-radius: 3px;}
.ends {display: flex; justify-content: space-between; font-size: 13px; opacity: .7;}
.day {border: 1px solid rgba(128,128,128,.3); border-top: 8px solid; border-radius: 12px;
      padding: 16px 20px; margin-bottom: 12px;}
.day b {font-size: 46px; display: block; line-height: 1.2;}
</style>
""", unsafe_allow_html=True)

load_dotenv()
OWM_API_KEY = os.environ.get("OPENWEATHER_API_KEY")
if not OWM_API_KEY:
    st.error("OPENWEATHER_API_KEY not found. Add it to .env or Streamlit secrets.")
    st.stop()

models, scaler, all_metrics = load_all_models_and_metrics()
if not models or scaler is None:
    load_all_models_and_metrics.clear()
    st.stop()

best = max(models, key=lambda n: (all_metrics.get(n) or {}).get('r2_score', 0))

st.sidebar.title("Controls")
chosen = st.sidebar.selectbox("Forecast model", list(models), index=list(models).index(best),
                              format_func=MODEL_NAMES.get)
if st.sidebar.button("Refresh data"):
    get_3_day_forecast_data.clear()
st.sidebar.caption(f"Best test score: {MODEL_NAMES[best]}")

with st.spinner("Getting the latest forecast..."):
    features, display_df = get_3_day_forecast_data(OWM_API_KEY)
if not features:
    get_3_day_forecast_data.clear()
    st.stop()

X = scaler.transform(features)
pred = pd.DataFrame({name: model.predict(X).clip(0, 500) for name, model in models.items()})
times = pd.to_datetime(display_df['Forecast Time']).dt.tz_convert('Asia/Karachi').dt.tz_localize(None)
pred['time'] = times
now = pred[chosen].iloc[0]
_, name, colour, ink, advice = level(now)

st.title("Karachi air quality")
st.caption(f"Forecast from {times.iloc[0]:%A, %d %B, %I:%M %p} (Pakistan time)")

st.markdown(f"""
<div class="hero" style="background:{colour};color:{ink}">
  <div class="num">{now:.0f}</div>
  <div class="txt"><div class="cat">{name}</div><div>{advice}</div></div>
</div>
""", unsafe_allow_html=True)

widths = [50, 50, 50, 50, 100, 200]
bar = "".join(f'<span style="width:{w / 5}%;background:{lv[2]}"></span>' for w, lv in zip(widths, LEVELS))
st.markdown(f'<div class="scale">{bar}<i style="left:{now / 5}%"></i></div>'
            '<div class="ends"><span>0, good</span><span>500, hazardous</span></div>',
            unsafe_allow_html=True)

# Current pollutant readings
row = display_df.iloc[0]
for col, (label, value) in zip(st.columns(4), [
        ("PM2.5 (µg/m³)", row['pm2_5']), ("PM10 (µg/m³)", row['pm10']),
        ("Ozone (µg/m³)", row['o3']), ("Temperature (°C)", row['temp'])]):
    col.metric(label, f"{value:.1f}")

st.subheader("Next 3 days")
for col, (date, group) in zip(st.columns(3), list(pred.groupby(pred['time'].dt.date))[:3]):
    average = group[chosen].mean()
    _, cat, c, _, _ = level(average)
    col.markdown(f'<div class="day" style="border-top-color:{c}">{date:%a, %d %b}<b>{average:.0f}</b>'
                 f'{cat}<br><small>Peak {group[chosen].max():.0f}</small></div>', unsafe_allow_html=True)

st.subheader("Hour by hour")
top = max(150, float(pred[chosen].max()) * 1.15)
bands = pd.DataFrame([{"low": low, "high": min(lv[0], top), "colour": lv[2]}
                      for low, lv in zip([0, 50, 100, 150, 200, 300], LEVELS) if low < top])
background = alt.Chart(bands).mark_rect(opacity=0.18).encode(
    y=alt.Y('low:Q', title='AQI', scale=alt.Scale(domain=[0, top])), y2='high:Q',
    color=alt.Color('colour:N', scale=None))
line = alt.Chart(pred).mark_line(strokeWidth=3, color='#2F6FED').encode(
    x=alt.X('time:T', title=None), y=alt.Y(f'{chosen}:Q'),
    tooltip=[alt.Tooltip('time:T', format='%a %I %p'), alt.Tooltip(f'{chosen}:Q', format='.0f', title='AQI')])
st.altair_chart(background + line, use_container_width=True)

tab1, tab2, tab3 = st.tabs(["Compare models", "Model performance", "Raw data"])
with tab1:
    st.line_chart(pred.set_index('time').rename(columns=MODEL_NAMES))
with tab2:
    perf = pd.DataFrame([{"Model": MODEL_NAMES[n], "R² score": (m or {}).get('r2_score'),
                          "Average error (MAE)": (m or {}).get('mae')} for n, m in all_metrics.items()])
    st.dataframe(perf, hide_index=True)
    st.write(f"What matters most to {MODEL_NAMES[chosen]}")
    model = models[chosen]
    weight = model.feature_importances_ if hasattr(model, 'feature_importances_') else np.abs(model.coef_)
    st.bar_chart(pd.DataFrame({'Feature': FEATURE_NAMES, 'Importance': weight}).set_index('Feature'))
with tab3:
    table = display_df.join(pred.drop(columns='time').rename(columns=MODEL_NAMES))
    table['Forecast Time'] = times.dt.strftime('%Y-%m-%d %H:%M')
    st.dataframe(table, hide_index=True)
