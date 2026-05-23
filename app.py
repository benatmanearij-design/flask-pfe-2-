"""
Flask Application Entry Point
Minimal app creation with blueprint registration for clean modular structure
"""

from flask import Flask, render_template
from routes.nrtl_routes import nrtl_bp
from routes.uniquac_routes import uniquac_bp
from routes.unifac_routes import unifac_bp
from routes.vdw_routes import vdw_bp
from routes.pr_routes import pr_bp
from routes.srk_routes import srk_bp

# Create Flask app
app = Flask(__name__)

# Register blueprints
app.register_blueprint(nrtl_bp)
app.register_blueprint(uniquac_bp)
app.register_blueprint(unifac_bp)
app.register_blueprint(vdw_bp)
app.register_blueprint(pr_bp)
app.register_blueprint(srk_bp)


@app.route('/')
def index():
    """Landing page."""
    return render_template('home.html')


@app.route('/modeles')
def page_modeles():
    """Model selection page."""
    return render_template('index.html')


if __name__ == '__main__':
    # ASCII-only prints for Windows consoles (e.g. cp1252).
    # use_reloader=False avoids a subprocess on Windows (cleaner logs; no pipe deadlocks).
    print("Starting Flask app (debug=True, use_reloader=False).", flush=True)
    app.run(debug=True, use_reloader=False)
