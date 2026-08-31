    import pandas as pd
    from sklearn.model_selection import train_test_split

    CSV = r"E:\Final year project\data\Data_Entry_2017.csv"
    OUT_TRAIN = r"E:\Final year project\data\train.csv"
    OUT_VAL   = r"E:\Final year project\data\val.csv"

    DISEASES = [
        "Atelectasis",
        "Cardiomegaly",
        "Effusion",
        "Infiltration",
        "Mass",
        "Nodule",
        "Pneumonia"
    ]

    df = pd.read_csv(CSV)

    # Create multi-label columns
    for d in DISEASES:
        df[d] = df["Finding Labels"].apply(lambda x: 1 if d in x else 0)

    df = df[["Image Index"] + DISEASES]

    train_df, val_df = train_test_split(
        df, test_size=0.15, random_state=42
    )

    train_df.to_csv(OUT_TRAIN, index=False)
    val_df.to_csv(OUT_VAL, index=False)

    print("✅ train.csv and val.csv created (7 diseases)")
