from utils.data_preprocess import load_data, preprocess_products
products_df, _ = load_data()
products_df = preprocess_products(products_df)
print('product_vector' in products_df.columns)
print(products_df['product_vector'].iloc[0])
print(len(products_df['product_vector'].iloc[0]))
