import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import numpy as np
    import matplotlib.pyplot as plt
    import pandas as pd
    from dysts.flows import Lorenz #doing Lorenz for now


    return Lorenz, np, pd


@app.cell
def _(Lorenz):
    #data variables and composition in order
    transient = 2000
    n_train = 6000
    gap = 100
    n_val = 10
    n_test = 30
    sync = 200
    truth = 1000
    model = Lorenz()
    #returns length of integrated trajectory
    #needed_rows(transient, n_train, gap, n_val, n_test, sync, truth)
    def needed_rows(transient, tr, gap, val, test, sc, th):
        return transient + tr + gap + (val + test) * (sc+th)
    
    #make the time series
    t, data = model.make_trajectory(needed_rows(transient, n_train, gap, n_val, n_test, sync, truth), pts_per_period=100, resample=True, return_times=True, standardize=False)
    return data, gap, model, n_test, n_train, n_val, sync, t, transient, truth


@app.cell
def _(data, model, pd, t):
    #generate dataframe
    print(data.shape) #56100,3

    #metadata
    lspectrum = model.lyapunov_spectrum_estimated
    lmax = model.maximum_lyapunov_estimated
    dky = model.kaplan_yorke_dimension
    dt = t[1]-t[0]

    print(dt)

    df = pd.DataFrame({
        "x": data[:, 0],
        "y": data[:, 1],
        "z": data[:, 2]
    })
    return (df,)


@app.cell
def _(df, gap, n_test, n_train, n_val, sync, transient, truth):
    df_transient = df.iloc[0:transient]
    df_training = df.iloc[transient:transient+n_train]
    df_gap = df.iloc[transient+n_train:transient+n_train+gap]
    df_val = df.iloc[transient+n_train+gap:transient+n_train+gap+(n_val*(sync+truth))]
    df_test = df.tail(n_test*(sync+truth))

    print(df_transient)
    print(df_training)
    print(df_gap)
    print(df_val)
    print(df_test)
    return


@app.cell
def _(model, n_test, np, sync, truth):
    a = np.array([
        [1,2,3],
        [4,5,6]
    ])
    print(n_test*(sync+truth))

    print(model.lyapunov_spectrum_estimated)
    return


if __name__ == "__main__":
    app.run()
