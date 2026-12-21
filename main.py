from src.evaluate import *
from src.plots import eda,gridplot,report
if __name__=='__main__':
    setup()
    eda()
    split()
    print(baseline())
    select()
    gridplot()
    print(evaluate().to_string())
    report()
