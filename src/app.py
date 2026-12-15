"""Canteen Prep Planner. Run: streamlit run src/app.py"""
import csv
import html
import os
import sys
from datetime import datetime, timedelta

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from common import DAYTYPES, FEATURES, add_features, load_ledger, nb_ppf

st.set_page_config(page_title="Canteen Prep Planner", page_icon="🍽️", layout="centered")
st.markdown("""
<style>
.stApp{background:linear-gradient(135deg,#fffaf4,#fff4e8 45%,#f0f8f5)}
[data-testid="stMainBlockContainer"],.main .block-container{max-width:1080px;padding-top:5rem;padding-bottom:3rem}
[data-testid="stHeader"]{background:transparent}
.hero{background:linear-gradient(120deg,#df5734,#f58b45 55%,#ffb86c);border-radius:25px;padding:32px;color:white;margin-bottom:22px;box-shadow:0 10px 30px #e85d3638;position:relative;overflow:hidden}
.hero::after{content:"🍴";position:absolute;right:20px;bottom:-25px;font-size:140px;opacity:.12;pointer-events:none}
.hero h1{margin:0;padding:0;font-size:2.2rem;font-weight:800;color:white;line-height:1.3;position:relative;z-index:1}
.hero p{margin:12px 0 0;color:#fff8ef;line-height:1.7;position:relative;z-index:1}
.hero-tag{display:inline-block;background:#ffffff33;border:1px solid #ffffff44;border-radius:20px;padding:5px 12px;font-size:.72rem;font-weight:700;letter-spacing:1.5px;margin-bottom:12px}
[data-testid="stWidgetLabel"] p{font-weight:600;color:#374151}
[data-baseweb="select"]>div,[data-testid="stDateInput"] [data-baseweb="input"]{background:white;border:1px solid #ead9ca;border-radius:12px;min-height:46px}
[data-testid="stDateInput"] input{color:#374151;background:white;font-weight:500}
[data-testid="stDateInput"] [data-baseweb="input"]:hover,[data-baseweb="select"]>div:hover{border-color:#f58b45;box-shadow:0 3px 12px #f58b4520}
[data-testid="stRadio"]{background:#edf6ff;padding:14px 16px;border-radius:16px;border:1px solid #dceafa}
[data-testid="stToggle"]{background:#fff0df;padding:16px;border-radius:16px;border:1px solid #f5dfc8}
[data-testid="stSlider"],[data-testid="stSelectSlider"]{background:white;padding:16px 18px;border:1px solid #f0e4d8;border-radius:16px}
[data-testid="stExpander"]{background:white;border-radius:15px;border:1px solid #eadfd4;box-shadow:0 3px 10px #00000008}
[data-testid="stExpander"] summary{padding:14px;font-weight:600}
[data-testid="stExpander"] summary:hover{background:#fff2e5;border-radius:14px}
.stat{border-radius:20px;padding:22px 18px;box-shadow:0 5px 18px #0000000d;min-height:135px;transition:all .25s ease}
.stat:hover,.card:hover{transform:translateY(-4px);box-shadow:0 10px 24px #00000014}
.stat-icon{font-size:1.6rem;margin-bottom:10px}
.stat .v{font-size:2.1rem;font-weight:800;line-height:1.2}
.stat .l{color:#596579;font-size:.82rem;margin-top:8px;font-weight:500;line-height:1.5}
.stat-orange{background:linear-gradient(135deg,#ffe8d2,#fff8f0);border:1px solid #f5d9bd}.stat-orange .v{color:#c65d24}
.stat-green{background:linear-gradient(135deg,#dcfce7,#f0fdf4);border:1px solid #bbdfc7}.stat-green .v{color:#16805b}
.stat-yellow{background:linear-gradient(135deg,#fef3c7,#fffaf0);border:1px solid #f2df9c}.stat-yellow .v{color:#a66b16}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:18px;margin:14px 0 18px}
.card{background:white;border-radius:20px;padding:20px;box-shadow:0 5px 18px #0000000c;border:1px solid #f0e2d5;border-top:4px solid #f58b45;color:#1f2937;transition:all .25s ease}
.card .top{display:flex;justify-content:space-between;align-items:center;gap:8px}.card .name{font-weight:700;color:#374151}.card .emoji{font-size:1.8rem;background:#fff2e5;border-radius:14px;padding:8px}
.card .make{font-size:2.5rem;font-weight:800;color:#e87539;line-height:1.2;margin-top:14px}.card .make small{font-size:.8rem;font-weight:500;color:#6b7280}
.bar{position:relative;height:10px;border-radius:8px;background:#edf2ef;margin:16px 0 8px}.range{position:absolute;top:0;height:10px;border-radius:8px;background:linear-gradient(90deg,#93c5fd,#60a5fa)}.mark{position:absolute;top:-4px;width:5px;height:18px;border-radius:4px;background:#e87539;box-shadow:0 0 0 3px #ffedd5}
.sub{color:#6b7280;font-size:.8rem;line-height:1.6}.chip{display:inline-block;padding:5px 12px;border-radius:999px;font-size:.72rem;font-weight:700;margin-top:12px}
.low{background:#dcfce7;color:#166534}.med{background:#fef3c7;color:#92400e}.high{background:#fee2e2;color:#991b1b}
.note{background:linear-gradient(120deg,#fff4d6,#fffaf0);border-left:5px solid #f59e0b;border-radius:14px;padding:18px 20px;margin:18px 0;color:#493a22;line-height:1.7}
.save{background:linear-gradient(120deg,#dcfce7,#f0fdf4);border-left:5px solid #10b981;border-radius:14px;padding:16px 20px;margin:14px 0;color:#166534;font-size:.9rem;line-height:1.6}
.stTabs [data-baseweb="tab-list"]{gap:10px;background:#fff0df;padding:7px;border-radius:14px}.stTabs [data-baseweb="tab"]{border-radius:10px;padding:12px 20px;font-weight:600;flex:1}.stTabs [aria-selected="true"]{background:#e87539!important;color:white!important}.stTabs [aria-selected="true"] p{color:white!important}.stTabs [data-baseweb="tab-highlight"]{display:none}
.stButton>button,.stDownloadButton>button{background:linear-gradient(135deg,#e87539,#f59e52);color:white;border:none;border-radius:12px;padding:12px 22px;font-weight:600;box-shadow:0 4px 12px #e875392e;transition:all .2s ease}
.stButton>button:hover,.stDownloadButton>button:hover{background:#d95d25;color:white;transform:translateY(-2px)}
[data-testid="stDataFrame"],[data-testid="stDataEditor"]{border:1px solid #eadfd4;border-radius:14px;overflow:hidden}
@media(max-width:600px){.hero{padding:22px}.hero h1{font-size:1.6rem}.grid{grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}.card,.stat{padding:12px}.card .make{font-size:1.8rem}.stat .v{font-size:1.4rem}.stTabs [data-baseweb="tab"]{padding:8px}}
</style>
""", unsafe_allow_html=True)

EMOJI = {"IDLI":"🍚","DOSA":"🥞","PONGAL":"🍲","POORI":"🫓","VEG_MEALS":"🍛","BIRYANI":"🍗","CURD_RICE":"🥣","EGG_FRIED_RICE":"🍳","CHAPATI_KURMA":"🫓","SAMOSA":"🥟","MEDU_VADA":"🍩","VEG_SANDWICH":"🥪","FRUIT_SALAD":"🍓","COLD_COFFEE":"🧋","TEA":"☕","BAJJI":"🌶️"}
PRIORITY = {"Avoid waste a lot":0.5,"Avoid waste":0.75,"Balanced":1.0,"Avoid running out":2.0,"Avoid running out a lot":3.0}
PERISH = {"Keeps longer":0.5,"Normal":1.0,"Spoils faster":1.5,"Spoils much faster":2.0}
WEATHER = {"☀️ Dry":0.0,"🌦️ Light rain":5.0,"⛈️ Heavy rain":25.0}

@st.cache_resource
def load_model():
    return joblib.load("outputs/model_v2.joblib")

@st.cache_data
def load_data():
    return load_ledger(), pd.read_csv("data/item_master_cost_matrix.csv").set_index("item_id")

try:
    bundle = load_model()
    base, cost = load_data()
except FileNotFoundError as e:
    st.error(f"Missing file: {e.filename}. Run clean.py, then planner.py, from the project folder first.")
    st.stop()

model, k_item, k_glob, CAP_Q = bundle["model"], bundle["k_item"], bundle["k_global"], bundle["cap_quantile"]
last_date = base["service_date"].max().date()

def guess_day_type(d):
    md = (d.month, d.day)
    if (5,5) <= md <= (7,27) or md >= (11,17) or md <= (1,4):
        return "vacation"
    if (10,27) <= md <= (11,14) or (4,14) <= md <= (5,2):
        return "exam_week"
    return "saturday" if d.weekday() == 5 else "weekday"

def newsvendor(mu,k,Cu,Co,mult):
    cr = mult * Cu / (mult * Cu + Co)
    q = nb_ppf(min(cr,0.999),mu,k)
    return float(min(q,nb_ppf(CAP_Q,mu,k)))

def expected_units(q,mu,k):
    upper = int(nb_ppf(0.9999,mu,k))+30
    d = np.arange(0,upper)
    pm = stats.nbinom.pmf(d,k,k/(k+max(mu,0.01)))
    return float((np.clip(q-d,0,None)*pm).sum()), float((np.clip(d-q,0,None)*pm).sum())

def log_row(path,header,row):
    os.makedirs("outputs",exist_ok=True)
    new = not os.path.exists(path)
    with open(path,"a",newline="",encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)

def stat_card(value,label,icon,color):
    return f'<div class="stat stat-{color}"><div class="stat-icon">{icon}</div><div class="v">{value}</div><div class="l">{label}</div></div>'

def item_card(r):
    hi = max(r["p90"],r["q"],1)*1.1
    left,width = 100*r["p10"]/hi,100*(r["p90"]-r["p10"])/hi
    risk = r["risk"]
    cls,txt = ("low","Low risk of running out") if risk<20 else ("med","Medium risk of running out") if risk<40 else ("high","High risk of running out")
    return (f'<div class="card"><div class="top"><span class="name">{html.escape(r["Item"])}</span>'
            f'<span class="emoji">{EMOJI.get(r["item_id"],"🍽️")}</span></div>'
            f'<div class="make">{int(round(r["q"]))} <small>to make</small></div>'
            f'<div class="bar"><div class="range" style="left:{left:.1f}%;width:{width:.1f}%"></div>'
            f'<div class="mark" style="left:{100*r["q"]/hi:.1f}%"></div></div>'
            f'<div class="sub">Usually sells {r["p10"]:.0f} to {r["p90"]:.0f} &middot; use within {r["shelf"]} h</div>'
            f'<span class="chip {cls}">● {txt}</span></div>')

st.markdown('<div class="hero"><div class="hero-tag">SMART FOOD MANAGEMENT</div><h1>🍽️ Canteen Prep Planner</h1><p>Choose the day. We tell you how much of each item to make, so less food is wasted and fewer items run out.</p></div>',unsafe_allow_html=True)
st.caption(f"📊 Based on sales data up to {last_date.strftime('%d %b %Y')}.")

# Dynamic calendar: type a date or select one.
today = datetime.now().date()
day = st.date_input("📅 Which day?", value=today, min_value=datetime(2000,1,1).date(), max_value=datetime(2100,12,31).date(), format="DD/MM/YYYY", help="Type a date or select one from the calendar.")
st.caption(f"Selected day: {day.strftime('%A, %d %B %Y')}")
if day <= last_date:
    st.warning("Please select a date after the last recorded sales date for demand forecasting.")
    st.stop()
if day.weekday() == 6:
    st.warning("Sunday selected. Check whether the canteen will be open and adjust day type or service capacity if needed.")
if (day-last_date).days > 7:
    st.caption("Forecast uses historical sales only; predictions far beyond the last recorded date may be less reliable.")

c1,c2 = st.columns(2)
event_on = c1.toggle("🎉 Event on campus",value=False,key=f"event_{day}")
weather = c2.radio("Weather",list(WEATHER),horizontal=True,key=f"wx_{day}")
priority = st.select_slider("⚖️ What matters more today?",options=list(PRIORITY),value="Balanced",help="Slide right: items run out less, but more food may be left over. Slide left: the opposite.")
mult,rain = PRIORITY[priority],WEATHER[weather]
with st.expander("🚨 Canteen closing early or closed? (power cut, water shortage…)"):
    open_pct = st.slider("How much of normal service will happen?",0,100,100,5,format="%d%%")
    closure_note = st.text_input("Reason", "") if open_pct<100 else ""
with st.expander("⚙️ More settings: spoilage, temperature, day type (optional)"):
    monthly_temp = base.loc[base["service_date"].dt.month==day.month,"temp_c"].mean()
    if pd.isna(monthly_temp):
        monthly_temp = base["temp_c"].mean()
    if pd.isna(monthly_temp):
        monthly_temp = 30.0
    def_temp = float(round(monthly_temp,1))
    temp = st.slider("Temperature (°C)",20.0,45.0,float(np.clip(def_temp,20,45)),0.5,key=f"t_{day}")
    gdt = guess_day_type(day)
    day_type = st.selectbox("Day type",DAYTYPES,index=DAYTYPES.index(gdt),key=f"dt_{day}")
    perish = st.select_slider("How quickly does the food spoil?",options=list(PERISH),value="Normal",help="Faster spoilage makes leftovers more costly, so the planner prepares less.")
wm = PERISH[perish]

try:
    items = base.sort_values("service_date").groupby("item_id").tail(1)
    new = pd.DataFrame({"service_date":pd.Timestamp(day),"item_id":items["item_id"].values,"meal_slot":items["meal_slot"].values,"day_type":day_type,"event_flag":int(event_on),"rain_mm":rain,"temp_c":temp,"units_sold":np.nan,"censored":np.nan})
    full = pd.concat([base[["service_date","item_id","meal_slot","day_type","event_flag","rain_mm","temp_c","units_sold","censored"]],new]).sort_values(["item_id","service_date"]).reset_index(drop=True)
    feat = add_features(full)
    feat = feat[feat["service_date"]==pd.Timestamp(day)].copy()
    frac = open_pct/100
    feat["mu"] = np.clip(model.predict(feat[FEATURES]),0.5,None)*frac
    ev_pct = None
    if event_on and frac>0:
        off = feat.copy()
        off["event_flag"] = 0
        mu_off = np.clip(model.predict(off[FEATURES]),0.5,None)*frac
        ev_pct = 100*(feat["mu"].sum()/mu_off.sum()-1)
except Exception as e:
    st.error(f"Sorry, the plan could not be built ({type(e).__name__}). Check the inputs or re-run planner.py.")
    st.stop()

def recommend(m,wm=1.0):
    out = []
    for _,r in feat.iterrows():
        it = str(r["item_id"])
        k = k_item.get(it,k_glob)
        Cu,Co = cost.loc[it,"shortage_cost_per_unit"],cost.loc[it,"waste_cost_per_unit"]*wm
        mu = r["mu"]
        q = 0.0 if frac==0 else newsvendor(mu,k,Cu,Co,m)
        w,s_ = (0.0,0.0) if frac==0 else expected_units(q,mu,k)
        qh = np.round((r["roll4_daytype"] if pd.notna(r["roll4_daytype"]) else mu)*1.10*(frac if frac else 0))
        wh,sh = (0.0,0.0) if frac==0 else expected_units(qh,mu,k)
        risk = 100*float(stats.nbinom.sf(q,k,k/(k+max(mu,0.01)))) if frac else 0.0
        out.append({"item_id":it,"Item":cost.loc[it,"item_name"],"slot":r["meal_slot"],"q":q,"q_usual":qh,"p10":float(nb_ppf(0.1,mu,k)),"p50":float(nb_ppf(0.5,mu,k)),"p90":float(nb_ppf(0.9,mu,k)),"risk":risk,"waste_cost":w*Co,"short_cost":s_*Cu*m,"usual_cost":wh*Co+sh*Cu*m,"shelf":int(cost.loc[it,"shelf_life_hours"])})
    return pd.DataFrame(out)

res = recommend(mult,wm)
s1,s2,s3 = st.columns(3)
s1.markdown(stat_card(f"{int(res['q'].sum()):,}","Portions to make in total","🍽️","orange"),unsafe_allow_html=True)
s2.markdown(stat_card(f"₹{res['waste_cost'].sum():,.0f}","Expected waste","🌱","green"),unsafe_allow_html=True)
s3.markdown(stat_card(f"{res['risk'].mean():.0f}%","Average chance an item runs out","📊","yellow"),unsafe_allow_html=True)
risky = res[res["risk"]>=35].sort_values("risk",ascending=False)
msg = f"<b>💡 {pd.Timestamp(day).strftime('%A')}:</b> make about <b>{int(res['q'].sum()):,}</b> portions in total. "
if open_pct<100:
    msg += f"Planned for {open_pct}% of normal service. "
if ev_pct is not None:
    msg += f"The event adds roughly <b>{ev_pct:.0f}%</b> to demand. "
if len(risky):
    msg += "Watch these, they may run out: <b>"+", ".join(html.escape(n) for n in risky["Item"].head(3))+"</b>."
else:
    msg += "No item looks likely to run out."
st.markdown(f'<div class="note">{msg}</div>',unsafe_allow_html=True)
total_now = res["waste_cost"].sum()+res["short_cost"].sum()
total_usual = res["usual_cost"].sum()
if open_pct>0 and total_usual-total_now>0:
    st.markdown(f'<div class="save">💰 Compared with the usual rule (last similar days + 10%), this plan is expected to cost about <b>₹{total_usual-total_now:,.0f} less</b> today (waste plus lost sales). Model estimate only: the 90-day back-test in <code>outputs/policy_comparison.csv</code> checks it against real outcomes.</div>',unsafe_allow_html=True)
slots_present = [s for s in ["breakfast","lunch","snacks"] if s in set(res["slot"])]
tabs = st.tabs([{"breakfast":"🌅 Breakfast","lunch":"🍛 Lunch","snacks":"☕ Snacks"}[s] for s in slots_present])
for tab,s in zip(tabs,slots_present):
    t = res[res["slot"]==s]
    tab.markdown('<div class="grid">'+"".join(item_card(r) for _,r in t.iterrows())+"</div>",unsafe_allow_html=True)
sheet = pd.DataFrame({"date":str(day),"slot":res["slot"],"item":res["Item"],"make_this_many":res["q"].round(0).astype(int),"usually_sells_low":res["p10"].round(0).astype(int),"usually_sells_high":res["p90"].round(0).astype(int),"risk_of_running_out_pct":res["risk"].round(0).astype(int),"use_within_hours":res["shelf"]})
st.download_button("⬇️ Download prep sheet (CSV)",sheet.to_csv(index=False).encode("utf-8"),file_name=f"prep_sheet_{day}.csv",mime="text/csv")
st.caption("The blue bar is the range an item sells on about 8 out of 10 days. The orange line is what we suggest you make. Planning help only: always check food safety and shelf life yourself.")
with st.expander("✏️ Change a quantity yourself"):
    st.write("Know something we don't? Type your own number and a reason. It is saved.")
    ed = pd.DataFrame({"item_id":res["item_id"],"Item":res["Item"],"We suggest":res["q"].round(0).astype(int),"Your number":res["q"].round(0).astype(int),"Reason":""})
    edited = st.data_editor(ed,hide_index=True,width="stretch",disabled=["Item","We suggest"],column_config={"item_id":None},key=f"ed_{day}_{mult}_{event_on}_{open_pct}_{weather}")
    who = st.text_input("Your name","canteen manager")
    if st.button("Save my changes"):
        changed = edited[edited["Your number"]!=edited["We suggest"]]
        if changed.empty:
            st.info("You haven't changed anything.")
        elif (changed["Reason"].str.strip()=="").any():
            st.error("Please write a reason for every changed item.")
        elif (changed["Your number"]<0).any():
            st.error("A quantity cannot be negative.")
        else:
            for _,r in changed.iterrows():
                log_row("outputs/overrides_log.csv",["timestamp","service_date","item_id","recommended","override","reason","user","model"],[datetime.now().isoformat(timespec="seconds"),day,r["item_id"],r["We suggest"],r["Your number"],r["Reason"],who,"model_v2"])
            st.success(f"Saved {len(changed)} change(s).")
if open_pct<100 and st.button("Save this day as an unusual closure"):
    log_row("outputs/closure_days.csv",["timestamp","service_date","share_open_pct","reason"],[datetime.now().isoformat(timespec="seconds"),day,open_pct,closure_note])
    st.success("Saved. Leave this date out when the model is next retrained.")
with st.expander("📊 Cost trade-off (for review)"):
    st.write("Expected cost for this day if you change the priority:")
    tb = []
    for name,m in PRIORITY.items():
        r_ = recommend(m,wm)
        tb.append({"Priority":name,"Multiplier":m,"Portions":int(r_["q"].sum()),"Waste ₹":round(r_["waste_cost"].sum()),"Shortage ₹":round(r_["short_cost"].sum()),"Total ₹":round(r_["waste_cost"].sum()+r_["short_cost"].sum())})
    st.dataframe(pd.DataFrame(tb),hide_index=True,width="stretch")
    st.caption(f"Model v2: censoring-aware gradient boosting, trained on data up to {bundle['cutoff']}. Costs from item_master_cost_matrix.csv (INR): waste = unit cost minus salvage; shortage = lost margin + 30% goodwill, times the multiplier; waste cost is scaled by the spoilage setting (x{wm}). Expected values cover this one day. Suggestions are capped at the 95th percentile of demand.")
st.markdown('<div style="text-align:center;margin-top:35px;padding:20px;border-top:1px solid #eadfd4;color:#8b7969;font-size:.8rem">🍽️ Canteen Prep Planner • Intelligent Food Demand Planning<br>Prepare smarter. Serve better. Waste less.</div>',unsafe_allow_html=True)
