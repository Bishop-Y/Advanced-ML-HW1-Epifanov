from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st


def parse_torque(value):
    if pd.isna(value):
        return np.nan, np.nan
    text = str(value).lower().replace(',', '')
    cleaned = ''
    for char in text:
        cleaned += char if char.isdigit() or char == '.' else ' '
    numbers = cleaned.split()
    if not numbers:
        return np.nan, np.nan
    torque = float(numbers[0]) * (9.80665 if 'kgm' in text else 1)
    rpm = float(numbers[-1]) if len(numbers) > 1 else np.nan
    return torque, rpm


def prepare_data(data, bundle):
    data = data.copy()
    for col in ['mileage', 'engine', 'max_power']:
        data[col] = pd.to_numeric(data[col].astype(str).str.split().str[0], errors='coerce')
        
    parsed = data['torque'].apply(parse_torque)
    data['torque'] = parsed.apply(lambda x: x[0])
    if 'max_torque_rpm' not in data:
        data['max_torque_rpm'] = parsed.apply(lambda x: x[1])
        
    data['name'] = data['name'].apply(lambda name: 'Land Rover' if str(name).strip() == 'Land Rover' or str(name).startswith('Land Rover ') else str(name).split()[0])
    cols = bundle['numeric_columns']
    data[cols] = data[cols].apply(pd.to_numeric, errors='coerce').fillna(bundle['medians'])
    
    if (data['engine'] <= 0).any():
        raise ValueError('Объём двигателя должен быть больше нуля.')
    
    if not np.isfinite(data[cols].to_numpy()).all():
        raise ValueError('Числовые признаки не должны содержать бесконечность.')
    
    data[['engine', 'seats']] = data[['engine', 'seats']].astype(int)
    return data


def predict(data, bundle):
    data = prepare_data(data, bundle)
    cols = bundle['numeric_columns']
    scaled = bundle['scaler'].transform(data[cols])
    numeric = scaled[:, [col != 'seats' for col in cols]]
    categorical = bundle['encoder'].transform(data[bundle['categorical_columns']])
    
    power = (data['max_power'] / (data['engine'] / 1000)).to_numpy().reshape(-1, 1)
    power = bundle['power_scaler'].transform(power)
    
    features = np.column_stack([numeric, categorical, power])
    return np.expm1(bundle['model'].predict(features))

st.set_page_config(page_title='Стоимость автомобиля', layout='wide')


@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).with_name('model.pickle'))


@st.cache_data
def load_eda_data():
    url = 'https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv'
    data = pd.read_csv(url)
    data = data.drop_duplicates(subset=data.columns.drop('selling_price')).reset_index(drop=True)
    return prepare_data(data, bundle)


@st.cache_data
def show_eda(data, chart):
    if chart == 'Цена и логарифм цены':
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].hist(data['selling_price'], bins=60)
        axes[0].set(title='Цена', xlabel='selling_price', ylabel='Количество')
        axes[1].hist(np.log1p(data['selling_price']), bins=60)
        axes[1].set(title='Логарифм цены', xlabel='log(1 + selling_price)', ylabel='Количество')
    elif chart == 'Цена по категориям':
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        for col, ax in zip(['fuel', 'seller_type', 'transmission', 'owner'], axes.flat):
            sns.boxplot(data=data, x=col, y='selling_price', ax=ax)
            ax.set_yscale('log')
            ax.set_title(f'Цена по {col}')
            ax.tick_params(axis='x', rotation=20)
    elif chart == 'Корреляции Пирсона':
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(data.corr(method='pearson', numeric_only=True), ax=ax)
        ax.set_title('Heatmap коэффициентов корреляции')
    else:
        fig = sns.pairplot(data.select_dtypes(include='number'), corner=True).figure
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


@st.cache_data
def show_weights(weights):
    selected = weights.abs().nlargest(20).index
    fig, ax = plt.subplots(figsize=(10, 7))
    weights.loc[selected].sort_values().plot.barh(ax=ax)
    ax.set(xlabel='Коэффициент в модели', title='20 наибольших коэффициентов по модулю')
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(weights.rename('Коэффициент').to_frame())


bundle = load_model()
st.title('Оценка стоимости автомобиля')
st.caption('Линейная модель с логарифмированием цены.')
prediction_tab, eda_tab, weights_tab = st.tabs(['Прогноз', 'Графики', 'Коэффициенты'])

with prediction_tab:
    required = ['name', 'year', 'km_driven', 'fuel', 'seller_type', 'transmission',
                'owner', 'mileage', 'engine', 'max_power', 'torque', 'seats']
    st.write('Загрузите CSV в исходном формате задания. Столбец selling_price не требуется.')
    st.caption('Нужные столбцы: ' + ', '.join(required))
    example = pd.DataFrame([
        ['Maruti Swift Dzire VDI', 2014, 145500, 'Diesel', 'Individual', 'Manual',
         'First Owner', '23.4 kmpl', '1248 CC', '74 bhp', '190Nm@ 2000rpm', 5],
        ['Hyundai i20 Sportz Diesel', 2010, 127000, 'Diesel', 'Individual', 'Manual',
         'First Owner', '23.0 kmpl', '1396 CC', '90 bhp', '22.4 kgm at 1750-2750rpm', 5],
    ], columns=required)
    st.download_button('Скачать пример CSV', example.to_csv(index=False).encode('utf-8'),
                       file_name='example.csv', mime='text/csv', on_click='ignore')
    uploaded = st.file_uploader('CSV с автомобилями', type='csv')
    
    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded)
            missing = [col for col in required if col not in data]
            if missing:
                st.error('Не хватает столбцов: ' + ', '.join(missing))
            elif data.empty:
                st.error('В CSV нет автомобилей.')
            elif data[['name', 'fuel', 'seller_type', 'transmission', 'owner']].isna().any().any():
                st.error('Заполните пропуски в названиях и категориальных признаках.')
            elif data['name'].astype(str).str.strip().eq('').any():
                st.error('Название автомобиля не должно быть пустым.')
            else:
                result = data.copy()
                result['predicted_price'] = predict(data, bundle)
                st.dataframe(result, hide_index=True)
                st.download_button('Скачать прогнозы', result.to_csv(index=False).encode('utf-8'),
                                   file_name='predictions.csv', mime='text/csv')
        except (ValueError, TypeError, IndexError) as error:
            st.error(f'Не удалось обработать CSV: {error}')

with eda_tab:
    notebooks = sorted(Path(__file__).parent.glob('*.ipynb'))
    if notebooks:
        st.caption('Ноутбуки проекта: ' + ', '.join(path.name for path in notebooks))
    chart = st.selectbox('График', ['Цена и логарифм цены', 'Цена по категориям', 'Корреляции Пирсона', 'Pairplot'])
    try:
        with st.spinner('Загружаем график...'):
            show_eda(load_eda_data(), chart)
    except (OSError, ValueError) as error:
        st.error(f'Не удалось построить графики: {error}')

with weights_tab:
    weights = pd.Series(bundle['model'].coef_, index=bundle['feature_names'])
    show_weights(weights)
