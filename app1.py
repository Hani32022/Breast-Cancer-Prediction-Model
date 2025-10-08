import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# العنوان الرئيسي للتطبيق
st.title("نظام التنبؤ بسرطان الثدي باستخدام الذكاء الاصطناعي")
st.write("---")

# تحميل البيانات
@st.cache_data
def load_data():
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['Target'] = data['target']
    return df, data

df, data = load_data()

# عرض معلومات عن البيانات
st.header("معلومات عن بيانات سرطان الثدي")

if st.checkbox("عرض البيانات الخام"):
    st.subheader("البيانات الخام")
    st.write(df.head())

if st.checkbox("عرض معلومات البيانات"):
    st.subheader("معلومات البيانات")
    st.write(f"عدد العينات: {df.shape[0]}")
    st.write(f"عدد الميزات: {df.shape[1] - 1}")  # ناقص العمود المستهدف
    st.write(f"الحالات الخبيثة: {len(df[df['Target'] == 0])}")
    st.write(f"الحالات الحميدة: {len(df[df['Target'] == 1])}")

if st.checkbox("عرض الإحصائيات الوصفية"):
    st.subheader("الإحصائيات الوصفية")
    st.write(df.describe())

# عرض رسوم بيانية
st.header("التحليل البصري للبيانات")

if st.checkbox("عرض مصفوفة الارتباط"):
    st.subheader("مصفوفة الارتباط")
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(df.corr(), annot=False, linewidths=1, ax=ax)
    st.pyplot(fig)

if st.checkbox("عرض توزيع البيانات"):
    st.subheader("توزيع البيانات")
    col1, col2 = st.columns(2)
    
    with col1:
        feature1 = st.selectbox("اختر الميزة الأولى:", df.columns[:-1])
        fig, ax = plt.subplots()
        df[feature1].hist(bins=30, ax=ax)
        ax.set_title(f"توزيع {feature1}")
        st.pyplot(fig)
    
    with col2:
        feature2 = st.selectbox("اختر الميزة الثانية:", df.columns[:-1], index=1)
        fig, ax = plt.subplots()
        df[feature2].hist(bins=30, ax=ax)
        ax.set_title(f"توزيع {feature2}")
        st.pyplot(fig)

# تدريب النموذج
st.header("تدريب نموذج التنبؤ")

# تقسيم البيانات
X = df.drop('Target', axis=1)
y = df['Target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# تقييس البيانات
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# تدريب النموذج
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# تقييم النموذج
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

st.subheader("أداء النموذج")
st.write(f"دقة النموذج: {accuracy:.4f}")

if st.checkbox("عرض تقرير التصنيف"):
    st.subheader("تقرير التصنيف")
    report = classification_report(y_test, y_pred, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    st.write(report_df)

if st.checkbox("عرض مصفوفة الارتباك"):
    st.subheader("مصفوفة الارتباك")
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_xlabel('التنبؤ')
    ax.set_ylabel('الحقيقة')
    ax.set_title('مصفوفة الارتباك')
    st.pyplot(fig)

# التنبؤ ببيانات جديدة
st.header("التنبؤ بحالات جديدة")

st.subheader("أدخل قيم الميزات للتنبؤ:")

# إنشاء أعمدة للإدخال
col1, col2, col3 = st.columns(3)

input_data = []
with col1:
    for i in range(10):
        feature_name = df.columns[i]
        min_val = float(df[feature_name].min())
        max_val = float(df[feature_name].max())
        default_val = float(df[feature_name].mean())
        value = st.number_input(f"{feature_name}", min_value=min_val, max_value=max_val, value=default_val)
        input_data.append(value)

with col2:
    for i in range(10, 20):
        feature_name = df.columns[i]
        min_val = float(df[feature_name].min())
        max_val = float(df[feature_name].max())
        default_val = float(df[feature_name].mean())
        value = st.number_input(f"{feature_name}", min_value=min_val, max_value=max_val, value=default_val)
        input_data.append(value)

with col3:
    for i in range(20, 30):
        feature_name = df.columns[i]
        min_val = float(df[feature_name].min())
        max_val = float(df[feature_name].max())
        default_val = float(df[feature_name].mean())
        value = st.number_input(f"{feature_name}", min_value=min_val, max_value=max_val, value=default_val)
        input_data.append(value)

# زر التنبؤ
if st.button("تنبؤ"):
    input_array = np.array(input_data).reshape(1, -1)
    input_scaled = scaler.transform(input_array)
    prediction = model.predict(input_scaled)[0]
    prediction_proba = model.predict_proba(input_scaled)[0]
    
    st.subheader("نتيجة التنبؤ:")
    if prediction == 1:
        st.success("✅ النتيجة: حميد (غير سرطاني)")
    else:
        st.error("❌ النتيجة: خبيث (سرطاني)")
    
    st.write(f"احتمالية أن تكون الحالة حميدة: {prediction_proba[1]:.4f}")
    st.write(f"احتمالية أن تكون الحالة خبيثة: {prediction_proba[0]:.4f}")

# معلومات إضافية
st.write("---")
st.header("معلومات عن النموذج")
st.write("""
هذا النموذج يستخدم خوارزمية Random Forest للتنبؤ بسرطان الثدي بناءً على 30 ميزة مختلفة.
- *الحميد (Benign)*: يعني أن الورم غير سرطاني
- *الخبيث (Malignant)*: يعني أن الورم سرطاني
""")

st.info("💡 ملاحظة: هذا النموذج للأغراض التعليمية فقط ولا يجب استخدامه للتشخيص الطبي الفعلي.")