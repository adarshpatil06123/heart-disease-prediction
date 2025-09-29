import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('default')
sns.set_palette("husl")

class HeartDiseaseAnalysis:
    def __init__(self, data_path):
        """Initialize the analysis with the heart disease dataset"""
        self.data = pd.read_csv(data_path)
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
    def load_and_explore_data(self):
        """Load and explore the dataset"""
        print("=" * 60)
        print("HEART DISEASE DATASET ANALYSIS")
        print("=" * 60)
        
        print("\n1. Dataset Overview:")
        print(f"Dataset shape: {self.data.shape}")
        print(f"\nFirst few rows:")
        print(self.data.head())
        
        print(f"\nDataset info:")
        print(self.data.info())
        
        print(f"\nTarget distribution:")
        target_counts = self.data['target'].value_counts()
        print(target_counts)
        print(f"Target distribution (%):")
        print(target_counts / len(self.data) * 100)
        
        # Check for missing values
        print(f"\nMissing values:")
        print(self.data.isnull().sum())
        
        # Basic statistics
        print(f"\nBasic statistics:")
        print(self.data.describe())
        
        return self.data
    
    def prepare_data(self):
        """Prepare data for modeling"""
        # Separate features and target
        self.X = self.data.drop('target', axis=1)
        self.y = self.data['target']
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42, stratify=self.y
        )
        
        print(f"\nData prepared for modeling:")
        print(f"Training set: {self.X_train.shape[0]} samples")
        print(f"Test set: {self.X_test.shape[0]} samples")
        print(f"Number of features: {self.X_train.shape[1]}")
        
    def train_decision_tree(self, max_depth=None):
        """Train a Decision Tree Classifier"""
        dt_classifier = DecisionTreeClassifier(
            random_state=42, 
            max_depth=max_depth,
            min_samples_split=2,
            min_samples_leaf=1
        )
        
        dt_classifier.fit(self.X_train, self.y_train)
        
        # Predictions
        y_train_pred = dt_classifier.predict(self.X_train)
        y_test_pred = dt_classifier.predict(self.X_test)
        
        # Accuracy
        train_accuracy = accuracy_score(self.y_train, y_train_pred)
        test_accuracy = accuracy_score(self.y_test, y_test_pred)
        
        print(f"\nDecision Tree Results (max_depth={max_depth}):")
        print(f"Training Accuracy: {train_accuracy:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        print(f"Overfitting Score: {train_accuracy - test_accuracy:.4f}")
        
        return dt_classifier, train_accuracy, test_accuracy
    
    def visualize_decision_tree(self, dt_classifier, max_depth=3):
        """Visualize the decision tree"""
        plt.figure(figsize=(20, 12))
        
        # Create a simplified tree for visualization
        if dt_classifier.tree_.max_depth > max_depth:
            # Train a simpler tree for visualization
            simple_dt = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
            simple_dt.fit(self.X_train, self.y_train)
            dt_to_plot = simple_dt
        else:
            dt_to_plot = dt_classifier
            
        plot_tree(dt_to_plot, 
                 feature_names=self.X.columns, 
                 class_names=['No Disease', 'Disease'],
                 filled=True,
                 rounded=True,
                 fontsize=10)
        
        plt.title(f'Decision Tree Visualization (max_depth={max_depth})', fontsize=16)
        plt.tight_layout()
        plt.savefig('decision_tree_visualization.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def analyze_overfitting(self):
        """Analyze overfitting by testing different tree depths"""
        print("\n" + "=" * 60)
        print("OVERFITTING ANALYSIS")
        print("=" * 60)
        
        depths = range(1, 21)
        train_scores = []
        test_scores = []
        
        for depth in depths:
            dt = DecisionTreeClassifier(max_depth=depth, random_state=42)
            dt.fit(self.X_train, self.y_train)
            
            train_score = accuracy_score(self.y_train, dt.predict(self.X_train))
            test_score = accuracy_score(self.y_test, dt.predict(self.X_test))
            
            train_scores.append(train_score)
            test_scores.append(test_score)
        
        # Plot the results
        plt.figure(figsize=(12, 8))
        plt.plot(depths, train_scores, 'o-', label='Training Accuracy', linewidth=2)
        plt.plot(depths, test_scores, 'o-', label='Test Accuracy', linewidth=2)
        plt.xlabel('Max Depth')
        plt.ylabel('Accuracy')
        plt.title('Decision Tree: Training vs Test Accuracy by Max Depth')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('overfitting_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Find optimal depth
        optimal_depth = depths[np.argmax(test_scores)]
        print(f"Optimal max_depth for best test accuracy: {optimal_depth}")
        print(f"Best test accuracy: {max(test_scores):.4f}")
        
        return optimal_depth
    
    def train_random_forest(self, n_estimators=100):
        """Train a Random Forest Classifier"""
        print("\n" + "=" * 60)
        print("RANDOM FOREST ANALYSIS")
        print("=" * 60)
        
        rf_classifier = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=42,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1
        )
        
        rf_classifier.fit(self.X_train, self.y_train)
        
        # Predictions
        y_train_pred_rf = rf_classifier.predict(self.X_train)
        y_test_pred_rf = rf_classifier.predict(self.X_test)
        
        # Accuracy
        train_accuracy_rf = accuracy_score(self.y_train, y_train_pred_rf)
        test_accuracy_rf = accuracy_score(self.y_test, y_test_pred_rf)
        
        print(f"\nRandom Forest Results (n_estimators={n_estimators}):")
        print(f"Training Accuracy: {train_accuracy_rf:.4f}")
        print(f"Test Accuracy: {test_accuracy_rf:.4f}")
        print(f"Overfitting Score: {train_accuracy_rf - test_accuracy_rf:.4f}")
        
        return rf_classifier, train_accuracy_rf, test_accuracy_rf
    
    def compare_models(self):
        """Compare Decision Tree vs Random Forest"""
        print("\n" + "=" * 60)
        print("MODEL COMPARISON")
        print("=" * 60)
        
        # Train optimal decision tree
        optimal_depth = self.analyze_overfitting()
        dt_classifier, dt_train_acc, dt_test_acc = self.train_decision_tree(max_depth=optimal_depth)
        
        # Train random forest
        rf_classifier, rf_train_acc, rf_test_acc = self.train_random_forest()
        
        # Compare results
        comparison_data = {
            'Model': ['Decision Tree', 'Random Forest'],
            'Training Accuracy': [dt_train_acc, rf_train_acc],
            'Test Accuracy': [dt_test_acc, rf_test_acc],
            'Overfitting Score': [dt_train_acc - dt_test_acc, rf_train_acc - rf_test_acc]
        }
        
        comparison_df = pd.DataFrame(comparison_data)
        print("\nModel Comparison:")
        print(comparison_df)
        
        # Visualize comparison
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Accuracy comparison
        models = ['Decision Tree', 'Random Forest']
        train_accs = [dt_train_acc, rf_train_acc]
        test_accs = [dt_test_acc, rf_test_acc]
        
        x = np.arange(len(models))
        width = 0.35
        
        axes[0].bar(x - width/2, train_accs, width, label='Training Accuracy', alpha=0.8)
        axes[0].bar(x + width/2, test_accs, width, label='Test Accuracy', alpha=0.8)
        axes[0].set_xlabel('Models')
        axes[0].set_ylabel('Accuracy')
        axes[0].set_title('Model Accuracy Comparison')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(models)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Overfitting comparison
        overfitting_scores = [dt_train_acc - dt_test_acc, rf_train_acc - rf_test_acc]
        axes[1].bar(models, overfitting_scores, alpha=0.8, color=['red', 'blue'])
        axes[1].set_xlabel('Models')
        axes[1].set_ylabel('Overfitting Score (Train - Test)')
        axes[1].set_title('Overfitting Comparison')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return dt_classifier, rf_classifier
    
    def analyze_feature_importance(self, dt_classifier, rf_classifier):
        """Analyze and compare feature importance"""
        print("\n" + "=" * 60)
        print("FEATURE IMPORTANCE ANALYSIS")
        print("=" * 60)
        
        # Get feature importances
        dt_importance = dt_classifier.feature_importances_
        rf_importance = rf_classifier.feature_importances_
        
        # Create feature importance dataframe
        importance_df = pd.DataFrame({
            'Feature': self.X.columns,
            'Decision_Tree': dt_importance,
            'Random_Forest': rf_importance
        })
        
        # Sort by Random Forest importance
        importance_df = importance_df.sort_values('Random_Forest', ascending=False)
        
        print("\nFeature Importance Comparison:")
        print(importance_df)
        
        # Visualize feature importance
        fig, axes = plt.subplots(1, 2, figsize=(20, 8))
        
        # Decision Tree feature importance
        axes[0].barh(importance_df['Feature'], importance_df['Decision_Tree'], alpha=0.8)
        axes[0].set_xlabel('Importance')
        axes[0].set_title('Decision Tree Feature Importance')
        axes[0].grid(True, alpha=0.3)
        
        # Random Forest feature importance
        axes[1].barh(importance_df['Feature'], importance_df['Random_Forest'], alpha=0.8, color='green')
        axes[1].set_xlabel('Importance')
        axes[1].set_title('Random Forest Feature Importance')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('feature_importance_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return importance_df
    
    def cross_validation_evaluation(self, dt_classifier, rf_classifier):
        """Evaluate models using cross-validation"""
        print("\n" + "=" * 60)
        print("CROSS-VALIDATION EVALUATION")
        print("=" * 60)
        
        # Perform 10-fold cross-validation
        cv_scores_dt = cross_val_score(dt_classifier, self.X, self.y, cv=10, scoring='accuracy')
        cv_scores_rf = cross_val_score(rf_classifier, self.X, self.y, cv=10, scoring='accuracy')
        
        print(f"\nDecision Tree Cross-Validation Results:")
        print(f"Mean Accuracy: {cv_scores_dt.mean():.4f} (+/- {cv_scores_dt.std() * 2:.4f})")
        print(f"All CV Scores: {cv_scores_dt}")
        
        print(f"\nRandom Forest Cross-Validation Results:")
        print(f"Mean Accuracy: {cv_scores_rf.mean():.4f} (+/- {cv_scores_rf.std() * 2:.4f})")
        print(f"All CV Scores: {cv_scores_rf}")
        
        # Visualize cross-validation results
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        plt.boxplot([cv_scores_dt, cv_scores_rf], labels=['Decision Tree', 'Random Forest'])
        plt.ylabel('Cross-Validation Accuracy')
        plt.title('Cross-Validation Score Distribution')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        x = np.arange(1, 11)
        plt.plot(x, cv_scores_dt, 'o-', label='Decision Tree', linewidth=2)
        plt.plot(x, cv_scores_rf, 'o-', label='Random Forest', linewidth=2)
        plt.xlabel('CV Fold')
        plt.ylabel('Accuracy')
        plt.title('Cross-Validation Scores by Fold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('cross_validation_results.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return cv_scores_dt, cv_scores_rf
    
    def hyperparameter_tuning(self):
        """Perform hyperparameter tuning for both models"""
        print("\n" + "=" * 60)
        print("HYPERPARAMETER TUNING")
        print("=" * 60)
        
        # Decision Tree hyperparameter tuning
        dt_params = {
            'max_depth': [3, 5, 7, 10, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
        
        dt_grid = GridSearchCV(
            DecisionTreeClassifier(random_state=42),
            dt_params,
            cv=5,
            scoring='accuracy',
            n_jobs=-1
        )
        dt_grid.fit(self.X_train, self.y_train)
        
        print("\nDecision Tree - Best Parameters:")
        print(dt_grid.best_params_)
        print(f"Best CV Score: {dt_grid.best_score_:.4f}")
        
        # Random Forest hyperparameter tuning
        rf_params = {
            'n_estimators': [50, 100, 200],
            'max_depth': [3, 5, 7, None],
            'min_samples_split': [2, 5, 10]
        }
        
        rf_grid = GridSearchCV(
            RandomForestClassifier(random_state=42),
            rf_params,
            cv=5,
            scoring='accuracy',
            n_jobs=-1
        )
        rf_grid.fit(self.X_train, self.y_train)
        
        print("\nRandom Forest - Best Parameters:")
        print(rf_grid.best_params_)
        print(f"Best CV Score: {rf_grid.best_score_:.4f}")
        
        # Test the tuned models
        tuned_dt_score = accuracy_score(self.y_test, dt_grid.predict(self.X_test))
        tuned_rf_score = accuracy_score(self.y_test, rf_grid.predict(self.X_test))
        
        print(f"\nTuned Decision Tree Test Accuracy: {tuned_dt_score:.4f}")
        print(f"Tuned Random Forest Test Accuracy: {tuned_rf_score:.4f}")
        
        return dt_grid.best_estimator_, rf_grid.best_estimator_
    
    def generate_detailed_report(self, dt_classifier, rf_classifier):
        """Generate detailed classification reports"""
        print("\n" + "=" * 60)
        print("DETAILED CLASSIFICATION REPORTS")
        print("=" * 60)
        
        # Decision Tree predictions
        dt_predictions = dt_classifier.predict(self.X_test)
        
        print("\nDecision Tree Classification Report:")
        print(classification_report(self.y_test, dt_predictions))
        
        # Random Forest predictions
        rf_predictions = rf_classifier.predict(self.X_test)
        
        print("\nRandom Forest Classification Report:")
        print(classification_report(self.y_test, rf_predictions))
        
        # Confusion matrices
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Decision Tree confusion matrix
        cm_dt = confusion_matrix(self.y_test, dt_predictions)
        sns.heatmap(cm_dt, annot=True, fmt='d', cmap='Blues', ax=axes[0])
        axes[0].set_title('Decision Tree Confusion Matrix')
        axes[0].set_xlabel('Predicted')
        axes[0].set_ylabel('Actual')
        
        # Random Forest confusion matrix
        cm_rf = confusion_matrix(self.y_test, rf_predictions)
        sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens', ax=axes[1])
        axes[1].set_title('Random Forest Confusion Matrix')
        axes[1].set_xlabel('Predicted')
        axes[1].set_ylabel('Actual')
        
        plt.tight_layout()
        plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def run_complete_analysis(self):
        """Run the complete analysis pipeline"""
        print("Starting comprehensive Decision Trees and Random Forests analysis...")
        
        # 1. Load and explore data
        self.load_and_explore_data()
        
        # 2. Prepare data
        self.prepare_data()
        
        # 3. Train initial models and analyze overfitting
        print("\n" + "=" * 60)
        print("INITIAL MODEL TRAINING")
        print("=" * 60)
        
        # Train a basic decision tree
        dt_basic, _, _ = self.train_decision_tree()
        
        # Visualize the decision tree
        self.visualize_decision_tree(dt_basic, max_depth=3)
        
        # 4. Compare models
        dt_classifier, rf_classifier = self.compare_models()
        
        # 5. Analyze feature importance
        importance_df = self.analyze_feature_importance(dt_classifier, rf_classifier)
        
        # 6. Cross-validation evaluation
        cv_scores_dt, cv_scores_rf = self.cross_validation_evaluation(dt_classifier, rf_classifier)
        
        # 7. Hyperparameter tuning
        tuned_dt, tuned_rf = self.hyperparameter_tuning()
        
        # 8. Generate detailed reports
        self.generate_detailed_report(tuned_dt, tuned_rf)
        
        print("\n" + "=" * 60)
        print("ANALYSIS COMPLETE!")
        print("=" * 60)
        
        # Summary
        print("\nKEY FINDINGS:")
        print("1. Decision Tree visualization shows the most important splits")
        print("2. Overfitting analysis helps determine optimal tree depth")
        print("3. Random Forest generally provides better generalization")
        print("4. Feature importance identifies the most predictive variables")
        print("5. Cross-validation provides robust performance estimates")
        print("6. Hyperparameter tuning improves model performance")
        
        return {
            'basic_dt': dt_basic,
            'optimal_dt': dt_classifier,
            'random_forest': rf_classifier,
            'tuned_dt': tuned_dt,
            'tuned_rf': tuned_rf,
            'feature_importance': importance_df,
            'cv_scores': {'dt': cv_scores_dt, 'rf': cv_scores_rf}
        }

# Main execution
if __name__ == "__main__":
    # Initialize analysis
    analysis = HeartDiseaseAnalysis('heart.csv')
    
    # Run complete analysis
    results = analysis.run_complete_analysis()
    
    print(f"\nAll visualizations saved as PNG files in the current directory.")
    print("Analysis completed successfully!")