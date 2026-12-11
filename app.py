import joblib
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(page_title="تشخیص ارقام", page_icon="🔢")

@st.cache_resource
def load():
    return joblib.load("model.pkl")

model = load()
max_value = 255.0

st.title("🔢 تشخیص ارقام دست‌نویس")
st.caption("مدل SVM با دقت ۹۷.۱٪")
file = st.file_uploader("📤 عکس یک رقم انگلیسی را انتخاب کنید", type=["png", "jpg", "jpeg"])

if file:
    original = Image.open(file)
    img = original.convert("L")
    if np.array(img).mean() > 127:
        img = ImageOps.invert(img)
    img = img.point(lambda p: p if p > 100 else 0)

    if img.getbbox() is None:
        st.warning("رقمی پیدا نشد")
    else:
        img = img.crop(img.getbbox())
        img.thumbnail((20, 20))
        small = Image.new("L", (28, 28), 0)
        small.paste(img, ((28 - img.width) // 2, (28 - img.height) // 2))
        x = np.array(small).reshape(1, -1) / 255 * max_value

        col1, col2 = st.columns(2)
        col1.image(original, caption="عکس شما", width=200)
        col2.metric("رقم تشخیص داده شده", str(model.predict(x)[0]))
        st.balloons()
