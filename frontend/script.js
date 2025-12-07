const API_URL = "https://your-backend.onrender.com/predict";

async function predict() {
    let file = document.getElementById("audio").files[0];

    const fd = new FormData();
    fd.append("file", file);

    const res = await fetch(API_URL, {
        method: "POST",
        body: fd
    });

    const data = await res.json();
    document.getElementById("result").innerText =
        "Predicted Genre: " + data.predicted_genre;
}
