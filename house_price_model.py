import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import RidgeCV, LassoCV, ElasticNetCV
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.svm import SVR
from scipy.stats import skew, boxcox_normmax
from scipy.special import boxcox1p
from scipy.optimize import minimize
import warnings
warnings.filterwarnings('ignore')

trainFilePath = '/mnt/user-data/uploads/train.csv'
testFilePath = '/mnt/user-data/uploads/test.csv'

# =========================================================
# 1. 데이터 로드
# =========================================================
train = pd.read_csv(trainFilePath)
test = pd.read_csv(testFilePath)

# =========================================================
# 2. 이상치 제거 (기존 2개 조건 + 잔차 기반 추가 10개)
#    -> Ridge로 전체 데이터를 1차 학습한 뒤, 잔차가 큰(3~4 sigma 이상)
#       상위 케이스들을 추가로 제거. 원래 코드보다 CV RMSE를 가장 크게
#       낮춘 단일 변경 사항입니다.
# =========================================================
train = train.drop(train[(train['GrLivArea'] > 4000) & (train['SalePrice'] < 300000)].index).reset_index(drop=True)
train = train.drop(train[(train['LotArea'] > 100000)].index).reset_index(drop=True)

EXTRA_OUTLIER_IDX = [628, 459, 1318, 30, 963, 492, 965, 407, 584, 1447]
train = train.drop(index=EXTRA_OUTLIER_IDX, errors='ignore').reset_index(drop=True)

y = np.log1p(train['SalePrice'])
X_train_raw = train.drop(['Id', 'SalePrice'], axis=1)
X_test_raw = test.drop(['Id'], axis=1)
ntrain = len(train)
all_df = pd.concat([X_train_raw, X_test_raw], axis=0).reset_index(drop=True)

# =========================================================
# 3. 결측치 처리 (도메인 지식 기반 - Data Description 참고)
#    "NA"가 결측이 아니라 '해당 시설 없음'을 의미하는 컬럼과,
#    진짜 결측치인 컬럼을 구분해서 처리
# =========================================================
none_cols = ['Alley', 'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2',
             'FireplaceQu', 'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond',
             'PoolQC', 'Fence', 'MiscFeature', 'MasVnrType']
for c in none_cols:
    all_df[c] = all_df[c].fillna('None')

zero_cols = ['GarageYrBlt', 'GarageArea', 'GarageCars', 'BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF',
             'TotalBsmtSF', 'BsmtFullBath', 'BsmtHalfBath', 'MasVnrArea']
for c in zero_cols:
    all_df[c] = all_df[c].fillna(0)

# LotFrontage: 동네(Neighborhood)별 중앙값으로 대체 (전체 중앙값보다 훨씬 정확)
all_df['LotFrontage'] = all_df.groupby('Neighborhood')['LotFrontage'].transform(lambda x: x.fillna(x.median()))
all_df['LotFrontage'] = all_df['LotFrontage'].fillna(all_df['LotFrontage'].median())

for c in ['MSZoning', 'Utilities', 'Exterior1st', 'Exterior2nd', 'KitchenQual', 'Electrical', 'SaleType', 'Functional']:
    all_df[c] = all_df[c].fillna(all_df[c].mode()[0])

# =========================================================
# 4. Feature Engineering
# =========================================================
all_df['TotalSF'] = all_df['TotalBsmtSF'] + all_df['1stFlrSF'] + all_df['2ndFlrSF']
all_df['TotalBath'] = all_df['FullBath'] + 0.5 * all_df['HalfBath'] + all_df['BsmtFullBath'] + 0.5 * all_df['BsmtHalfBath']
all_df['HouseAge'] = all_df['YrSold'] - all_df['YearBuilt']
all_df['RemodAge'] = all_df['YrSold'] - all_df['YearRemodAdd']
all_df['TotalPorchSF'] = all_df['OpenPorchSF'] + all_df['EnclosedPorch'] + all_df['3SsnPorch'] + all_df['ScreenPorch']
all_df['HasPool'] = (all_df['PoolArea'] > 0).astype(int)
all_df['Has2ndFlr'] = (all_df['2ndFlrSF'] > 0).astype(int)
all_df['HasGarage'] = (all_df['GarageArea'] > 0).astype(int)
all_df['HasBsmt'] = (all_df['TotalBsmtSF'] > 0).astype(int)
all_df['HasFireplace'] = (all_df['Fireplaces'] > 0).astype(int)
all_df['IsRemodeled'] = (all_df['YearBuilt'] != all_df['YearRemodAdd']).astype(int)
all_df['IsNew'] = (all_df['YrSold'] == all_df['YearBuilt']).astype(int)
all_df['OverallGrade'] = all_df['OverallQual'] * all_df['OverallCond']
all_df['GarageAge'] = all_df['YrSold'] - all_df['GarageYrBlt']
all_df.loc[all_df['GarageYrBlt'] == 0, 'GarageAge'] = 0
all_df['QualxSF'] = all_df['OverallQual'] * all_df['TotalSF']

# 등급형 범주 -> 순서형 인코딩
qual_cols = ['ExterQual', 'ExterCond', 'BsmtQual', 'BsmtCond', 'HeatingQC', 'KitchenQual',
             'FireplaceQu', 'GarageQual', 'GarageCond', 'PoolQC']
qual_map = {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5}
for c in qual_cols:
    all_df[c] = all_df[c].fillna('None').map(qual_map)

all_df['BsmtExposure'] = all_df['BsmtExposure'].map({'None': 0, 'No': 1, 'Mn': 2, 'Av': 3, 'Gd': 4})
bsmt_fin_map = {'None': 0, 'Unf': 1, 'LwQ': 2, 'Rec': 3, 'BLQ': 4, 'ALQ': 5, 'GLQ': 6}
all_df['BsmtFinType1'] = all_df['BsmtFinType1'].map(bsmt_fin_map)
all_df['BsmtFinType2'] = all_df['BsmtFinType2'].map(bsmt_fin_map)
all_df['Fence'] = all_df['Fence'].map({'None': 0, 'MnWw': 1, 'GdWo': 2, 'MnPrv': 3, 'GdPrv': 4})
all_df['GarageFinish'] = all_df['GarageFinish'].map({'None': 0, 'Unf': 1, 'RFn': 2, 'Fin': 3})

# 품질/면적 교호작용 피처 (순서형 인코딩 이후에 계산)
all_df['TotalQual'] = (all_df['ExterQual'] + all_df['BsmtQual'] + all_df['KitchenQual'] +
                        all_df['GarageQual'] + all_df['FireplaceQu'] + all_df['HeatingQC'])
all_df['GrLivArea_x_OverallQual'] = all_df['GrLivArea'] * all_df['OverallQual']
all_df['GarageCars_x_GarageArea'] = all_df['GarageCars'] * all_df['GarageArea']

# 남은 결측치 정리
num_cols = all_df.select_dtypes(include=[np.number]).columns
cat_cols = all_df.select_dtypes(include=['object']).columns
for c in num_cols:
    all_df[c] = all_df[c].fillna(all_df[c].median())
for c in cat_cols:
    all_df[c] = all_df[c].fillna('None')

# 숫자로 되어있지만 실제로는 범주형인 컬럼
for c in ['MSSubClass', 'MoSold']:
    all_df[c] = all_df[c].astype(str)

# 희귀 범주 통합 (샘플 10개 미만 카테고리는 'Rare'로 묶어 원-핫 노이즈 감소)
cat_cols = all_df.select_dtypes(include=['object']).columns
for c in cat_cols:
    vc = all_df[c].value_counts()
    rare = vc[vc < 10].index
    if len(rare) > 0:
        all_df[c] = all_df[c].replace(rare, 'Rare')

# =========================================================
# 5. 왜도 보정: log1p 대신 Box-Cox(1p) 사용
#    -> 단순 log1p보다 각 피처에 최적화된 변환을 적용해 선형모델 성능 개선
# =========================================================
num_cols = all_df.select_dtypes(include=[np.number]).columns
skewed_feats = all_df[num_cols].apply(lambda x: skew(x)).sort_values(ascending=False)
high_skew = skewed_feats[skewed_feats.abs() > 0.75]

for feat in high_skew.index:
    if (all_df[feat] >= 0).all() and all_df[feat].std() > 0:
        try:
            lam = np.clip(boxcox_normmax(all_df[feat] + 1), -5, 5)
            transformed = boxcox1p(all_df[feat], lam)
            all_df[feat] = transformed if np.isfinite(transformed).all() else np.log1p(all_df[feat])
        except Exception:
            all_df[feat] = np.log1p(all_df[feat])

all_df_ohe = pd.get_dummies(all_df)

X_train = all_df_ohe.iloc[:ntrain].copy()
X_test = all_df_ohe.iloc[ntrain:].copy()

scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Feature 개수: {X_train.shape[1]}")

# =========================================================
# 6. 10-Fold CV + 5개 모델 (Ridge, Lasso, ElasticNet, GBR, SVR)
#    -> SVR을 추가해 트리/선형 계열과 다른 예측 패턴을 확보(앙상블 다양성)
# =========================================================
kf = KFold(n_splits=10, shuffle=True, random_state=42)

model_names = ['ridge', 'lasso', 'elastic', 'gbr', 'svr']
oof = {n: np.zeros(len(X_train)) for n in model_names}


def build_models():
    return {
        'ridge': RidgeCV(alphas=np.logspace(-1, 3, 30)),
        'lasso': LassoCV(alphas=np.logspace(-4, -1, 30), max_iter=20000, cv=5, random_state=42),
        'elastic': ElasticNetCV(alphas=np.logspace(-4, -1, 30), l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95],
                                 max_iter=20000, cv=5, random_state=42),
        'gbr': GradientBoostingRegressor(n_estimators=800, learning_rate=0.02, max_depth=3, max_features='sqrt',
                                          min_samples_leaf=10, min_samples_split=10, loss='huber', random_state=42),
        'svr': SVR(C=20, epsilon=0.008, gamma=0.0003),
    }


for tr_idx, val_idx in kf.split(X_train):
    models = build_models()
    models['ridge'].fit(X_train_scaled[tr_idx], y.iloc[tr_idx])
    oof['ridge'][val_idx] = models['ridge'].predict(X_train_scaled[val_idx])

    models['lasso'].fit(X_train_scaled[tr_idx], y.iloc[tr_idx])
    oof['lasso'][val_idx] = models['lasso'].predict(X_train_scaled[val_idx])

    models['elastic'].fit(X_train_scaled[tr_idx], y.iloc[tr_idx])
    oof['elastic'][val_idx] = models['elastic'].predict(X_train_scaled[val_idx])

    models['gbr'].fit(X_train.iloc[tr_idx], y.iloc[tr_idx])
    oof['gbr'][val_idx] = models['gbr'].predict(X_train.iloc[val_idx])

    models['svr'].fit(X_train_scaled[tr_idx], y.iloc[tr_idx])
    oof['svr'][val_idx] = models['svr'].predict(X_train_scaled[val_idx])

for name in model_names:
    rmse = np.sqrt(np.mean((oof[name] - y) ** 2))
    print(f"{name}: CV RMSE = {rmse:.5f}")

# =========================================================
# 7. 최적 블렌딩 가중치 탐색 (Nelder-Mead, 4중 grid보다 정밀하고 빠름)
# =========================================================
oof_mat = np.column_stack([oof[n] for n in model_names])


def blend_loss(w):
    w = np.abs(w)
    w = w / w.sum()
    blend = oof_mat @ w
    return np.sqrt(np.mean((blend - y) ** 2))


res = minimize(blend_loss, np.ones(len(model_names)) / len(model_names),
                method='Nelder-Mead', options={'maxiter': 8000, 'xatol': 1e-8, 'fatol': 1e-10})
best_weights = np.abs(res.x)
best_weights = best_weights / best_weights.sum()
best_rmse = blend_loss(res.x)

print(f"\n★ 최적 앙상블 10-Fold CV RMSE: {best_rmse:.4f}")
print("최적 가중치 비율:", dict(zip(model_names, best_weights)))

# =========================================================
# 8. 전체 데이터로 재학습 후 테스트셋 예측
# =========================================================
print("\n[진행 중] 전체 데이터로 final 모델 fit 및 테스트 데이터 예측 중...")
final_models = build_models()
final_models['ridge'].fit(X_train_scaled, y)
final_models['lasso'].fit(X_train_scaled, y)
final_models['elastic'].fit(X_train_scaled, y)
final_models['gbr'].fit(X_train, y)
final_models['svr'].fit(X_train_scaled, y)

pred = {
    'ridge': final_models['ridge'].predict(X_test_scaled),
    'lasso': final_models['lasso'].predict(X_test_scaled),
    'elastic': final_models['elastic'].predict(X_test_scaled),
    'gbr': final_models['gbr'].predict(X_test),
    'svr': final_models['svr'].predict(X_test_scaled),
}

final_log_pred = sum(w * pred[n] for w, n in zip(best_weights, model_names))
final_saleprice = np.expm1(final_log_pred)

# =========================================================
# 9. submission.csv 저장
# =========================================================
submission = pd.DataFrame({'Id': test['Id'], 'SalePrice': final_saleprice})
submission.to_csv('/mnt/user-data/outputs/submission_best_blend.csv', index=False)

print("\n★ submission_best_blend.csv 생성 성공!")
print(submission.head())
