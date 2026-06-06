# AI Learning Engine Architecture

Historical Tickets → Text Extraction → Weak Labels / Analyst Labels → TF-IDF Features → Module Model + RCA Model → Similar Ticket Knowledge Base → Prediction + Resolution Recommendation.

Production learning loop:
1. Predict module/team/RCA.
2. Analyst approves or corrects.
3. Store correction.
4. Retrain weekly.
5. Promote high-confidence predictions to auto-routing.
