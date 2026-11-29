import kaggle  # pyright: ignore[reportMissingImports]


DATASET = "dheerprashantsingh/understanding-hybrid-recommendation-systems"


def main():
    kaggle.api.authenticate()

    files = kaggle.api.dataset_list_files(DATASET)
    print(files.files)

    kaggle.api.dataset_download_files(DATASET, path=".", unzip=True)
    kaggle.api.dataset_metadata(DATASET, path=".")

    datasets = kaggle.api.dataset_list(
        search="understanding-hybrid-recommendation-systems",
        file_type="csv",
        sort_by="hottest",
        size="all",
        license_name="CC0-1.0",
    )
    print(datasets)


if __name__ == "__main__":
    main()