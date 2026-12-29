"""Run every step: python -m src.pipeline"""

from src import bowlers, features, prepare_data, train


def main():
    counts = prepare_data.main()
    features.main()
    bowlers.main()
    train.main(counts)


if __name__ == "__main__":
    main()
