
Ajinkya's Stocks pick - Top 8 Sectors Top-5 picks (Fixed)
Files:
- streamlit_ajinkyas_sectorwise_top8_fixed.py : main Streamlit app (UI title: Ajinkya's Stocks pick)
- prewarm_cache.py                           : one-time prewarm script to download Top300 price history
How to use:
1) Run prewarm once to populate cache (recommended):
   python prewarm_cache.py --years 3
2) Install requirements:
   pip install -r requirements.txt
3) Run the app:
   streamlit run streamlit_ajinkyas_sectorwise_top8_fixed.py
Notes:
- This version improves sector mapping and avoids showing 'sector N/A' in the main list when possible.
