# CB Taxable Portfolio

### CB protocol rules

`streamlit_app.py` imports `main` from `cb_taxable_portfolio_app.py`. This is the
entry point deployed from `wmrcamp-web/cb-taxable-portfolio-app.py`, branch `main`.
The selection modules are ported from Backtest-Protocol's shared engine, including
Sharadar data acquisition, factor-first selection and taxable must-holds.

| Default | Value |
|---|---|
| Eligible market-cap pool | 125 |
| Return gate, factor, downside-beta and ranking window | 104 weeks |
| Return gate | Meet or exceed SPY over matching weekly closes |
| Varimax factors | 12 |
| Shadow cutoff | 0.40 |
| Non-shadow minimum absolute loading | 0.59 |
| Target positions | 16 |
| Severe-loss rule | All three, enabled |
| Gross-margin preference | Off |

When SPY's trailing **52-week** return at selection is **-12% or lower**, use
a 104-week window, a three-holdings-per-sector cap and return-ranked shadow
priority. Otherwise shadow priority uses downside beta. Factors are fitted before
the gate; new picks respect three holdings per dominant factor. Downside beta
requires at least 12 paired SPY-down weeks. The threshold is exploratory, not a
proven optimum or a guarantee of protection.

Sharadar supplies dated S&P 500 membership and market caps; sector classifications
are current vendor labels, not point-in-time GICS. The screen excludes Energy and
specified gold, cryptocurrency and duplicate-share tickers, plus DISCK, FOX, NWS,
TFCFA and UA. Missing required data stops selection; there is no Yahoo fallback.
Each screen fetches fresh data, but matching apps can still differ if dates,
settings or vendor snapshots differ. Legacy Yahoo helper modules remain only as
dependencies of the copied shared engine and are not used by the app.

Every CSV holding is a **must-hold at its entered portfolio percentage**, counts
toward the target and is reserved before new picks. It can override screening,
gate, loading, factor and sector rules, with warnings for overrides and missing
diagnostics. Remaining weight is divided equally among new picks; with no
must-holds, all selected holdings are equal-weighted. A 100%-allocated must-hold
list generates only those positions. Invalid or duplicate entries, allocations
above 100%, too few target slots, required missing prices or inability to allocate
remaining weight stop the screen; holdings are never silently discarded.
Period portfolio return is weighted by the actual allocations. Tax drag is a
displayed estimate, not a sell/hold optimizer.

Historical exit-policy and saved-backtest controls remain in Backtest Protocol:
this app selects an as-of portfolio and does not calculate forward-year returns.

Offline regressions (with `pytest` installed alongside the app dependencies):

```
python -m pytest -q test_protocol_rules.py
```

### How to run it on your own machine

Prerequisite: install `uv` if you don't already have it.

```
$ curl -LsSf https://astral.sh/uv/install.sh | sh
```

1. Sync the dependencies

   ```
   $ uv sync
   ```

2. Run the app

   ```
   $ uv run streamlit run streamlit_app.py
   ```

### Deploy publicly with Streamlit Community Cloud

The app can be hosted at a public `streamlit.app` URL. The repository includes
the Streamlit entry point (`streamlit_app.py`) and the locked dependencies
(`pyproject.toml` and `uv.lock`). The app requires licensed Sharadar access.
Add this to Streamlit **Secrets** (never commit the actual key):

```toml
SHARADAR_API_KEY = "your-private-key"
```

For local runs, `SHARADAR_API_KEY` may instead be an environment variable. Missing
credentials stop calculation explicitly. Existing `HOLDINGS_CSV` secrets remain
supported; no keys or holdings are written to repository files.

1. Commit and push the app files to the `main` branch of
   `wmrcamp-web/cb-taxable-portfolio-app.py`.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with the
   GitHub account that can access the repository, then choose **Create app**.
3. Select repository `wmrcamp-web/cb-taxable-portfolio-app.py`, branch `main`,
   and entry point `streamlit_app.py`.
4. In **Advanced settings**, select Python 3.13 to match `.python-version`, and
   choose an available custom app subdomain if desired.
5. Deploy. Community Cloud will provide a public URL and update the app when
   changes are pushed to the selected branch.

This deployment is public and does not require visitors to sign in. Do not
enter sensitive portfolio information into a public app. Keep local holdings
data and credentials out of Git commits.

#### Preload taxable holdings with Streamlit secrets

To preload holdings without committing them to the repository, open the app's
settings in Streamlit Community Cloud, select **Secrets**, and add a
`HOLDINGS_CSV` multiline string:

```toml
HOLDINGS_CSV = """
TICKER,ALLOCATION_PCT,GAIN_PCT,TERM
AAPL,15,25,LT
"""
```

Use the same CSV columns and `LT`/`ST` values accepted by the app. Save the
secret and redeploy or restart the app. If the secret is not configured, the
app uses its built-in example holding instead. Secrets keep the data out of
GitHub, but because this app is currently public, anyone who can use the app
may still see the preloaded holdings in the editable field or results.

### Deploy to Streamlit in Snowflake

The Snowflake project definition is in `snowflake.yml`. The database and schema
are set to `USER$.PUBLIC`, and the selected compute pool and query warehouse are
`SYSTEM_COMPUTE_POOL_CPU` and `COMPUTE_WH`. The app uses the Python 3.11
container runtime. Before deploying, configure an external access integration
that allows the HTTPS hosts listed below.

The app needs a compute pool that supports Streamlit container apps and a
warehouse for queries. Snowflake privileges and network rules may need to be
configured by an account administrator; compute resources can incur Snowflake
usage charges.

Attach Snowflake's shared PyPI artifact repository
(`snowflake.snowpark.pypi_shared_repository`) when creating/deploying the app,
and ensure the deployment role has the required repository usage grant. This
repository provides Python packages and is separate from external network
access. The app fetches membership, market caps, security metadata and adjusted prices
from `https://api.sharadar.com`; the external access integration must allow that
host and the deployment must supply `SHARADAR_API_KEY` privately.

The Snowflake CLI connection name prepared for this account is
`cb-taxable-portfolio`. Once the external access integration is configured and
the connection is authenticated, deploy from the repository root:

```
REPLACE_WITH_EXTERNAL_ACCESS_INTEGRATION
```

Only the source files explicitly listed in `snowflake.yml` are deployed.
Local secrets and `holdings.csv` are not included.
