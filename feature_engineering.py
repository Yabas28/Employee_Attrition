import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class Featureengineering(BaseEstimator, TransformerMixin):
    
    def fit(self, X, y=None):
        # Compute income threshold from training data only
        self.low_income_threshold_ = X['MonthlyIncome'].quantile(0.25)
        return self
    
    def transform(self, X):
        X = X.copy()
        
        # 1️⃣ Engagement Composite
        engagement_cols = [
            'JobSatisfaction',
            'EnvironmentSatisfaction',
            'RelationshipSatisfaction',
            'WorkLifeBalance',
            'JobInvolvement'
        ]
        X['EngagementScore'] = X[engagement_cols].mean(axis=1)
        
        # 2️⃣ Early Tenure Risk
        X['EarlyTenureFlag'] = (X['YearsInCurrentRole'] <= 2).astype(int)
        
        # 3️⃣ Low Income Risk
        X['LowIncomeFlag'] = (
            X['MonthlyIncome'] <= self.low_income_threshold_
        ).astype(int)
        
        # 4️⃣ Promotion Wait Ratio
        X['PromotionWaitRatio'] = (
            X['YearsSinceLastPromotion'] / (X['YearsAtCompany'] + 1)
        )
        
        # 5️⃣ Manager Stability Ratio
        X['ManagerStabilityRatio'] = (
            X['YearsWithCurrManager'] / (X['YearsAtCompany'] + 1)
        )
        
        # 6️⃣ Overtime Flag
        if 'OverTime_Yes' in X.columns:
            X['OverTimeFlag'] = X['OverTime_Yes']
        else:
            X['OverTimeFlag'] = (X['OverTime'] == 'Yes').astype(int)
        
        # 7️⃣ High Risk Interaction
        X['OT_LowIncome'] = (
            (X['OverTimeFlag'] == 1) &
            (X['LowIncomeFlag'] == 1)
        ).astype(int)
        
        # 8️⃣ Stability Index
        X['StabilityIndex'] = (
            X['YearsInCurrentRole'] +
            X['StockOptionLevel'] +
            X['JobLevel']
        )
        
        return X
