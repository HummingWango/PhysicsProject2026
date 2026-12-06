import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import numpy as np
    import matplotlib.pyplot as plt
    import pandas as pd
    from dysts.flows import Lorenz #doing Lorenz for now


    return Lorenz, np, pd, plt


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
    return (df_training,)


@app.cell
def _(df_training):
    #min-max scaling for each variable
    def scaling(x, min, max):
        min = x.min(axis=0)
        max = x.max(axis=0)
        return (x-min)/(max-min)

    #reverse scaling for each variable
    def reverse_scaling(y, min, max):
        return min + y*(max-min)

    tr = df_training.to_numpy()
    print(tr)
    tr_min = tr.min(axis=0)
    tr_max = tr.max(axis=0)

    training_scaled = scaling(tr, tr_min, tr_max)
    # print(training_scaled)

    training_reverse_scaled = reverse_scaling(training_scaled, tr_min, tr_max)
    print(training_reverse_scaled[-1, 0])
    print(tr[-1,0])
    print((training_reverse_scaled==tr).all())
    return (training_scaled,)


@app.cell
def _():
    #ESN
    from reservoirpy.nodes import Reservoir, Ridge

    return Reservoir, Ridge


@app.cell
def _(Reservoir, Ridge, np, training_scaled):
    reservoir = Reservoir(300, lr=0.5, sr = 0.9)
    readout = Ridge(ridge=1e-7)

    #regular feed-forward
    esnModel = reservoir >> readout
    # esnModel &= reservoir << readout

    #One-step time series inputs
    x_training = training_scaled[:5999]
    # print(len(x_training)) : 2999
    y_training = training_scaled[1:6000]
    # print(len(y_training)) : 2999

    esnModel = esnModel.fit(x_training, y_training, warmup=0)
    y_pred = np.empty((6000,3))
    x = y_training[-1]

    for i in range(6000):
        x = esnModel(x)
        y_pred[i] = x

    # print(y_pred)
    return (y_pred,)


@app.cell
def _(plt, y_pred):
    ax = plt.figure().add_subplot(projection='3d')
    ax.plot(*y_pred.T, lw=0.5)
    plt.show()
    return


if __name__ == "__main__":
    app.run()
