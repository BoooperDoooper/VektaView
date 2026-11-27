# VektaView

A small Python library for live, interactive vector graphics and plots in a native Windows window.

## Install

```
pip install vektaview
```

Requires Windows and Python 3.10 or newer.

## Quick start

```python
import vektaview as vv

window = vv.Window(title="Hello", width=900, height=600, theme="dark")
# ... create objects, widgets and behaviours here ...
vv.run()
```

See the `examples/` folder for complete scenes.

## License

MIT, see [LICENSE](LICENSE).
