from flask import Flask, request, render_template, Response, redirect, url_for, session, send_from_directory
import os, zipfile, shutil, time, queue
from train_callback import StreamLogger, log_queue

app = Flask(__name__)
app.secret_key = os.urandom(24)

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@app.route('/', methods=['GET', 'POST'])
def home():
    extracted_folders = []
    selected_model = "ResNet50"
    epochs = None
    batch_size = None
    freeze_layer = None

    dataset_path_hidden = os.path.join(app.config['UPLOAD_FOLDER'], 'Dataset')

    if request.method == 'POST':
        if 'upload_btn' in request.form:
            uploaded_file = request.files.get('file')
            if uploaded_file and uploaded_file.filename != '':
                extract_path = dataset_path_hidden
                if os.path.exists(extract_path):
                    shutil.rmtree(extract_path)
                zip_path = os.path.join(app.config['UPLOAD_FOLDER'], uploaded_file.filename)
                uploaded_file.save(zip_path)

                os.makedirs(extract_path, exist_ok=True)
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    zip_ref.extractall(extract_path)

                main_folders = [f for f in os.listdir(extract_path)
                                if os.path.isdir(os.path.join(extract_path, f))
                                and not f.startswith("__MACOSX")]

                if len(main_folders) == 1:
                    main_path = os.path.join(extract_path, main_folders[0])
                    for item in os.listdir(main_path):
                        shutil.move(os.path.join(main_path, item), os.path.join(extract_path, item))
                    shutil.rmtree(main_path)

                extracted_folders = [c for c in os.listdir(extract_path)
                                     if os.path.isdir(os.path.join(extract_path, c))
                                     and not c.startswith("__MACOSX")]

        elif 'train_btn' in request.form:
            selected_model = request.form.get('model', 'ResNet50')
            epochs = request.form.get('epochs', type=int) or 5
            batch_size = request.form.get('batch_size', type=int) or 32
            freeze_layer = request.form.get('freeze_layer', type=int) or 0

            from train import train_model
            if os.path.exists(dataset_path_hidden):
                callback_logger = StreamLogger()
                log_queue.queue.clear()

                graph_path, model_path = train_model(
                    dataset_path=dataset_path_hidden,
                    model_name=selected_model,
                    num_epochs=epochs,
                    batch_size=batch_size,
                    freeze_layer=freeze_layer,
                    callbacks=[callback_logger]
                )

                session['graph_path'] = graph_path
                session['model_file'] = os.path.basename(model_path)
                return redirect(url_for('train_result'))

    return render_template(
        'home.html',
        extracted_folders=extracted_folders,
        selected_model=selected_model,
        epochs=epochs,
        batch_size=batch_size,
        freeze_layer=freeze_layer,
        dataset_path_hidden=dataset_path_hidden
    )

@app.route("/train_stream")
def train_stream():
    def generate():
        while True:
            try:
                msg = log_queue.get(timeout=1)
                yield f"data: {msg}\n\n"
            except queue.Empty:
                time.sleep(0.1)
            except GeneratorExit:
                break
    return Response(generate(), mimetype="text/event-stream")

@app.route('/train_result')
def train_result():
    graph_path = session.get('graph_path')
    model_file = session.get('model_file')

    if not graph_path or not model_file:
        return redirect(url_for('home'))

    return render_template('train_result.html', 
                           model_graph=os.path.basename(graph_path), 
                           model_file=model_file)

@app.route('/download_model/<filename>')
def download_model(filename):
    model_dir = os.path.join(app.root_path, 'models')
    return send_from_directory(model_dir, filename, as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True)
