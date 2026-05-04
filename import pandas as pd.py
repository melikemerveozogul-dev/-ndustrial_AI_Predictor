import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
index_names = ['unit_nr', 'time_cycles']
setting_names = ['setting_1', 'setting_2', 'setting_3']
sensor_names = ['s_{}'.format(i) for i in range (1,22)]
col_names = index_names + setting_names + sensor_names
df = pd.read_csv('train_FD001.txt', sep=r'\s+', header=None, names=col_names, engine= 'python')
max_cycle = df.groupby('unit_nr')['time_cycles'].max().reset_index()
max_cycle.columns = ['unit_nr', 'max_life']
df= df.merge(max_cycle, on=['unit_nr'], how='left')
df['RUL'] = df['max_life'] - df ['time_cycles']
df.drop('max_life', axis=1, inplace=True)
stats = df.describe().T
zero_std_cols = stats[stats['std'] == 0].index.tolist()
print("temizlenen Sabit Sensörler:", zero_std_cols)
df.drop(columns=zero_std_cols, inplace=True)    
print("\nYeni Veri Seti Özeti (ilk 5 Satır):") 
print (df[['unit_nr','time_cycles', 'RUL'] + [col for col in df.columns if 's_' in col][:3]].head())
import matplotlib.pyplot as plt
motor1 = df[df['unit_nr'] == 1]
plt.figure(figsize=(10,5))
plt.plot(motor1['time_cycles'], motor1['s_4'], color='red')
plt.xlabel('Zaman (Döngü)')
plt.ylabel('Sensör Değeri (s_4)')
plt.title('Motor 1: Bozulmaya Doğru Sensör Değişimi')
plt.grid(True)
plt.savefig('motor_1_bozulmaya_doğru_sensör_değişimi.png')
plt.show()
son_deger = df[df['unit_nr'] == 1] ['s_4'].iloc[-1]
import seaborn as sns 
plt.figure(figsize=(12,6))
sns.boxplot(x='unit_nr', y='s_4', data=df)
plt.title('Tüm Motorlar İçin S_4 Sensör Değerleri Karşılaştırması')
plt.xlabel('Motor Numarası (unit_nr)')
plt.ylabel('Sensör Değeri (s_4)')
plt.savefig('tüm_motorlar_için_sensör_değeri_karşılaştırması_s_4.png')
plt.show()
kritik=motorlar = df.groupby('unit_nr')
plt.figure(figsize=(12, 6))
for i in range(1, 11):
    motor_data = df[df['unit_nr'] == i]
    plt.plot(motor_data['time_cycles'], motor_data['s_4'], label=f'Motor {i}')
plt.xlabel('Zaman (Döngü)')
plt.ylabel('Sensör Değeri (s_4)')
plt.title('İlk 10 Motorun Bozulma Eğilimleri')
plt.legend(loc='upper left', bbox_to_anchor=(1, 1)) # Lejantı dışarı alalım
plt.grid(True)
plt.savefig('ilk_10_motor_bozulma_eğilimi')
plt.show()
for i in df['unit_nr'].unique()[:10]:
    subset = df[df['unit_nr'] == i]
    plt.plot(subset['time_cycles'], subset['s_11'], label=f'Motor {i}')
plt.title('İlk 10 MotorunZaman Bazlı Sensör (s_11) Değişimi')
plt.xlabel('Zaman (Döngü)')
plt.ylabel('Sensör Değeri (s_11)')
plt.legend(loc= 'upper left', bbox_to_anchor=(1,1))
plt.grid(True)
plt.savefig('ilk_10_motor_zaman_bazlı_sensör_değişimi.png')
plt.show()
if son_deger > 1420:
    print(f"\nUYARI: Motor 1 için sensör değeri {son_deger}!Acil Bakım Planlanmalı.")
else:
    print(f"\nMotor 1 durumu: Normal. Mevcut değer: {son_deger}")
ozellikler = ['time_cycles','s_2','s_3','s_4','s_7','s_8','s_9','s_11','s_12','s_13','s_14','s_15','s_17','s_20','s_21',]
X = df[ozellikler]
Y = df['RUL']
model= RandomForestRegressor(n_estimators=100, random_state=42)
print("\nYapay zeka eğitiliyor, bu işlem verinin boyutuna göre birkaç saniye-dakika sürebilir")
model.fit(X,Y)
print("Eğitim tamamlandı!")
tahmin = model.predict(X.iloc[[0]])
gercek = Y.iloc[0]
print("-" * 30)
print(f"Modelin Tahmini Kalan Ömrü:{tahmin[0]:.2f} döngü")
print(f"Gerçek Kalan Ömür: {gercek} döngü")
print("-" * 30)
from sklearn.metrics import mean_absolute_error
tum_tahminler = model.predict(X)
ortalama_hata = mean_absolute_error(Y, tum_tahminler)
print(f"\nModelin Genel Başarısı (MAE): {ortalama_hata:.2f} döngü yanılma payı.")
plt.figure(figsize=(10,6))
plt.scatter(Y,tum_tahminler, alpha=0.3, 
color='blue', label= 'Tahminler')
plt.plot([Y.min(), Y.max()], [Y.min(), Y.max()], 'r--', label= 'Tam Doğruluk')
plt.xlabel('Gerçek Kalan Ömür (RUL)')
plt.ylabel('Yapay Zeka Tahmini')
plt.title('Tahmin Başarısı: Gerçek Değerler vs Model Tahminleri')
plt.legend()
plt.grid(True)
plt.savefig('tahmin_analizi.png')
plt.show()
importances = model.feature_importances_
feat_importances = pd.Series(importances,index=ozellikler)
plt.figure(figsize=(10,6))
feat_importances.nlargest(10).plot(kind='barh', color='teal')
plt.title('Modelin Karar Verirken En Çok baktığı 10 Özellik')
plt.xlabel('Önem Derecesi')
plt.savefig('sensör_önem_sırası.png')
plt.show()