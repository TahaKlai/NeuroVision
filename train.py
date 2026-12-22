from neurovision.training import train

if __name__ == "__main__":
    report = train()
    print(f"CNN {report['correct']}/{report['test']} | Logistic {report['baseline']:.2%}")
