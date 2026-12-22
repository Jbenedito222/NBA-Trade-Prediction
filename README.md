# NBA Offseason Trade Prediction Using Machine Learning
## Project Overview
This project was completed collaboratively in a group of 5: in respect to Data Science in Practice at the University of California, San Diego.

Our goal was to investigate whether NBA offseason trades could be predicted using player statistics, team performance, salary information, and contract characteristics.

## Dataset and Methods
* Analyzed 3,478 player-season observations spanning the 2015-16 through 2025-26 NBA seasons.
* Evaluated 43 features related to player performance, team performance, and financial information
* Used an XGBoost classification model to predict offseason trades.
* Evaluated model performance using PR-AUC, cross-validation, and SHAP feature explanations.

## Results
* Full XGBoost model test PR-AUC: 0.295
* Regular-season-only baseline PR-AUC: 0.156
* Chance PR-AUC: 0.126

Our full model achieved approximately 2.3 times the chance PR-AUC and outperformed the regular-season-only baseline.

## My contributions 
As a member of the research team, I:
* Led the initial data-cleaning checkpoint and helped prepare datasets for analysis
* Contributed exploratory data analysis and visualizations.
* Reviewed XGBoost evaluation results and contributed to interpreting model performance in the final research report.

### Project Files
* O3_FinalProject.ipynb - Final research report and analysis.
* ml/ - Machine learning model implementation and evaluation.
* results/ - Saved model predictions and results.
* data/ - Processed datasets.
* modules/ - Supporting scripts.

### Acknowledgements
This project was completed Collaboratively. Model development, research, and analysis represent the combined efforts of the project team.
