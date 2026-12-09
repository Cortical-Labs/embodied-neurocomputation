const dataStreams = ["cl_spikes", "cl_stims", "events"];

function createVisualiser(uniqueId, div) {

    const noSignalImg = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAHgAAAB4CAYAAAA5ZDbSAAAFGUlEQVR4AeybX2oUQRDGFwVFUQj4lLccIUfIUXKUHCVHyRFyhH2KT0JAURRE9zdQ4zDZ3hm3e3qqaz6xtv9VV1d/P3o2nc2+enp6+iOLq8Grnf6FVkCAQ+Pd7QRYgIMrEHx7OsECHFyB4NvTCRbgkApsZlM6wcFRC7AAB1cg+PZ0ggU4uALBt6cTLMDBFQi+PZ3gbQEOvtsNbk8nODh0ARbg4AoE355OsAAHVyD49nSCBTi4AsG3pxPcAY77IsBx2XY7E+BOhrgvAhyXbbczAe5kiPsiwHHZdjsT4E6GuC8CHJdttzMB7mSI+3IacNx9b2ZnAhwcdVOAPz487Mze7PdJNIyZH2XS8TDAeMoOw83/bwrwhwNgMyCm1GfM/ChTfvQznjLGW7emALcu9hr5C/Aaqldcs1nAvG9e3t3tzOZqxuPY5lB+PsRIGeNmzJu7hie/ZgF7EtFzLgJ8jE6gvmYB/7q62n29uemNR7bZ2/0+EKK8rTQL+OcB8LcDYDPeI824JuXJEmd2s4DjIFh2JwK8rL6rRw8DeHjV4b15dWWdJBAGsBM93aUhwO6QlE1oc4BPXa/smmUlj3oz5pWVvk60/wJcJ6VlVwGUXa0o7Wp1rGTcjHnLZrZM9M0BXkZGv1EF2C+bIpk1BXh4FeLRmVKAsaFvyo/+od+4znjr1hTg1sVeI38BXkP1imsKcEWx11hKgNdQveKaAjxD7JZdBLhlejNyF+AZIrXsUhzwu8fH/tsH9jtdK18/P/daUbf+qRLffuKocu56c2MSf7Rk3yTGMHfa/eCoQhzzpT4aXqxZHPD7A+Bjv9elbygAdfrmGL4pBc5db25M4qfWJsYwf9opX+KYL/WUX+n+4oBLJ6h4eQoIcJ5+7mdnA+YvGC/v/n3DgM9Px7/TtfbwIzfq1k9J29SiTp8ZbRs7dz2bb+Wn+/v+WxHUrX+qxNf2y3uq5UhJ28bwm4pVYzwbcI0ktcb5CuQAPn9VzaymQDbg3xcX/bcLeDzzCOVRhdW8DqAYP8Wyrhlt+o/Zj+vrPm/+iN7mUJ6aN4yFH/5mtIfjHupFAPP5qxlfG1njOoCYCGxrU9Km/5h9PwC2nHmPx9/s1LxhLPxsDiXt4biHejZgD5tQDmkFBDitTYiR4oC/3N7uuDJgvCfbtYGS92ePqvGIJl8z2nPyxM/mUNKeM6+mT3HANZPXWtMKCPC0Rk17ZAPmJ0e7JoxLHsk8ps24Upla43m054wRw+JRsoatS50+M3wtZsEyOxR7tZzHZemrZRHAXBGOGVcmu4pQDgVnk8M5tE056qkxYhDLjDXMl7r1U+JrMT2V4/1Z/pSlP2nKBuxJOOXyUgEBfqlJqJ5swFwNuCIcM65MKbVOzRvHwjcVhzXMn3rKjxjmR0k75UscfDDqQz/a9GPUzxljbsrGMYfxz6lnAz5nUc2pp4AA19N6lZUEeBXZ6y0qwPW0XmWlgoBXyV+LTiggwBMCtT4swK0TnMhfgCcEan1YgFsnOJG/AE8I1PqwALdOcCJ/AZ4QqPVhAc4m6DuAAPvmk52dAGdL6DuAAPvmk52dAGdL6DuAAPvmk52dAGdL6DuAAPvmk52dAGdL6DvAcoB973sz2QlwcNQCLMDBFQi+PZ1gAQ6uQPDt6QQLcHAFgm9PJ7g0YGfxBNgZkNLpCHBpRZ3FE2BnQEqnI8ClFXUWT4CdASmdjgCXVtRZPAF2BqR0OgJcWlFn8aoBdrbvzaTzFwAA//+lls3PAAAABklEQVQDABbknSXiEDtBAAAAAElFTkSuQmCC';
    const doneImg = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAHgAAAB4CAYAAAA5ZDbSAAAFbklEQVR4AeyaS2skVRTHT1cnPcrEMUaQEWck4AguFURGReyd+E1cCi5dOH4AwaVLP4ALdz5W8e1C0KXgCJ0RewYRjZkktj3pKnNq6OpTd7pSt2tu3dx76h84lVv3cR7/X266uVXJeDzOYHo1SAg/qhUAYNV4iQAYgJUroLw87GAAVq6A8vKwgwFYpQKdKQo7WDlqAAZg5QooLw87GICVK6C8POxgAFaugPLysIO7BVh5tR0sDztYOXQABmDlCigvDzsYgJUroLw87GAAVq6A8vKwg3PAei8ArJdtXhkA5zLovQCwXrZ5ZQCcy6D3AsB62eaVAXAug94LAOtlm1cGwLkMei+nA7ase7yX0g+j2anGcyzdlabd/PYXqrPSgoqbnRvXSdron78qZi66eY5cw+3F6N1Wb3dEyZc7K9vd1Ytrsp9S//dZyRajzVuOAGenwmX4472sUZa3vrtOdWbj+IvffiVpu/t/1y7jOXINt81FvRsngL86Abyi3ePndlaCy7DNOU3unQBuEhhr/CgAwH50PrMoAHxm0vsJ3BrgN4YDksblfLAzJWncJ40/a3987xOS9txbr1OdyfncZj/S77I2f2F695vPSNqyeU36jt++RnXWxG+TNa0BbpIM1rhXAIDdaxqURwBehkNRX2cBbz+8RcMnr5SMP5el8UFHE9bmwUdvd9TEjZM1nQb86uWnSBofZEhrDNg49ODDECe0GjjpLOAGWkW5BICjxGafNADbaxXlTAAW2N55+TWSxl/CxLB10zzkSF8Z1q6dPdGn6QuDktUuspgAwBYixTwFgGOmZ5H7SoAt/GFKYAq0Bpgf8kvjup/f7pM07pO2cXmLHn/p6ZLVvc3B4+Ya9iP9+m6bBx3L7s2cgn6jw0yW7yVcbnOfhMtt7pO2cWmLLr54pWT8ZKjOzDXsR/r13U6Mg45l92ZOPbzRYUqCexsFWvsXbRMcc9pXAIDb1/hMIzgBzJ+n8u2NZW2e06TSurc5eNzGrzzA4DY/ZKhbx3N4rjRzDR9imAcbNvemHxx0mIrg3koBJzvYKlLEk2JOHYBjpmeROwBbiBTzFACOmZ5F7gBsIVLMUwA4ZnoWuQOwhUgxTwHgmOlZ5A7AFiLFPOV+AMdcd2dyB2DlqAEYgJUroLy8KHZwj45pMBsVlmQTb1jW0j+LuOvpLW9xXQWKAnCSHtCjRx8WtuZR6I3p10XcC5NPXenuzU8UgL2poTAQACuEKksKFvD56ff02OH7uT0y+Yj+OP9mYXLswn+fy3qctOdx+fe0f6mIezi4yvkU1s/2ncRr00mwgHs0oX66l1uSHdAs2SyMv2Qtxo6c6zP3zb8zWivipr0H8ny4n42y1Hls1w4T1w7hLywFggU87W/T7XPD3A7Xr5ZUO1p/Nu/n8cnaM6UxFzfsd27H/YuFy1lvs4jL47yji8FAG0EDPhgMiY0/+6R+/54A5n62NgCz37ndSQTgZDPPZz6WnfzLlnmF2E5CTAo5uVMAgN1pGaQnAA4Si7ukANidlkF6cgg4yPo6nxQAK/8TAGAAVq6A8vLU7eAH7/xEq1qMD/Jt/y7VAd6cfEyr2rnjn231im6eOsDREWg5YQBuWeCzdq8O8M2HrtGqxg8PmoMIe6U6wGHL7T87APavudeIAOxVbv/BANi/5l4jArBXuf0HA2D/mnuNCMBe5fYfDID9a+41YnuAvZaBYFUKAHCVMkr6AVgJyKoyALhKGSX9AKwEZFUZAFyljJJ+AFYCsqoMAK5SRkk/ALsGGZg/AA4MiOt0ANi1ooH5A+DAgLhOB4BdKxqYPwAODIjrdADYtaKB+QPgwIC4TgeAXSsamD9vgAOruzPp/A8AAP//XOQbYAAAAAZJREFUAwCDj6ElX/936QAAAABJRU5ErkJggg==';

    const layout =
        [[ 0,  8, 16, 24, 32, 40, 48, 56],
         [ 1,  9, 17, 25, 33, 41, 49, 57],
         [ 2, 10, 18, 26, 34, 42, 50, 58],
         [ 3, 11, 19, 27, 35, 43, 51, 59],
         [ 4, 12, 20, 28, 36, 44, 52, 60],
         [ 5, 13, 21, 29, 37, 45, 53, 61],
         [ 6, 14, 22, 30, 38, 46, 54, 62],
         [ 7, 15, 23, 31, 39, 47, 55, 63]];

    const gameImg         = div.querySelector('#gameImage');
    const electrodeCanvas = div.querySelector('#electrodeCanvas');

    const electrodeContext = electrodeCanvas.getContext('2d', { alpha: true });

    let latestEventsData;

    const stepsElement = document.getElementById('steps');
    const observationsElement = document.getElementById('observations');
    const actionElement = document.getElementById('action');
    const encodeFreqsElement = document.getElementById('encodeFreqs');
    const decodeLogitsElement = document.getElementById('decodeLogits');
    const stepRewardElement = document.getElementById('stepReward');
    const totalRewardElement = document.getElementById('totalReward');

    // Colour definitions
    const spikeColorLow = '#f0e68c'; // Pastel Yellow
    const spikeColorHigh = '#ff984F'; // Deep Orange
    const spikeColors = []
    for (let i = 0; i <= 5; i++) {
        const ratio = i / 5;
        const r = Math.round((1 - ratio) * 240 + ratio * 255);
        const g = Math.round((1 - ratio) * 230 + ratio * 152);
        const b = Math.round((1 - ratio) * 140 + ratio * 79);
        spikeColors.push(`rgb(${r}, ${g}, ${b})`);
    }
    const stimColor = '#63fffc';  // Cyan

    let spikes = new Array(64).fill(0);
    let spikeDecay = new Array(64).fill(0);
    let stims = new Array(64).fill(0);
    let drawTime = 0
    let dpr = window.devicePixelRatio || 1;
    let lastDpr = 0;

    const decayFrames = 8;

    function reset() {

        const wasDone = latestEventsData?.state == 'done';

        //
        // Reset the visualisation to its initial state.
        //
        // This function is called when the visualisation system is reset, and is also called
        // when the visualisation is first created.
        //

        spikes.fill(0);
        spikeDecay.fill(0);
        stims.fill(0);

        latestEventsData = null;

        gameImg.src = wasDone ? doneImg : noSignalImg;
        electrodeContext.clearRect(0, 0, electrodeCanvas.width, electrodeCanvas.height);

        dpr = window.devicePixelRatio || 1;
        const dprChanged = dpr !== lastDpr;
        lastDpr = dpr;

        drawGame(dprChanged);
        drawElectrodeVisualiser(dprChanged);
    }

    function attributesReset(dataStreamName, initialAttributes) {
    }

    function attributesUpdated(dataStreamName, updatedAttributes) {
    }

    function process(dataStreamName, timestamp, data) {
        //
        // Called for EVERY (timestamp, data) pair in the data stream.
        //
        // Use this to modify any global state needed by draw().
        //

        if (dataStreamName == 'events') {
            latestEventsData = data;
            console.log(latestEventsData);
        }
        // Don't let spikes accumulate when we're not drawing.
        if (!latestEventsData || latestEventsData?.state == 'done') {
            return;
        }

        if (dataStreamName == 'cl_spikes') {
            spikes[data.channel]++;
            spikeDecay[data.channel] = decayFrames;
        }

        if (dataStreamName == 'cl_stims') {
            stims[data.channel] = 3;  // Mark as stimulated for 3 draw frames
        }
    }

    function get_row_index(electrode) {
        for (let row = 0; row < layout.length; row++) {
            for (let col = 0; col < layout[row].length; col++) {
                if (layout[row][col] === electrode) {
                    const idx = (row * layout[row].length + col);

                    return { row: row, col: col, idx: idx };
                }
            }
        }
        return null;
    }

    function draw(browserTimestampMs, dataStreamTimestamp) {
        dpr = window.devicePixelRatio || 1;
        const dprChanged = dpr !== lastDpr;
        lastDpr = dpr;

        const deltaT = browserTimestampMs - drawTime;

        if (!latestEventsData) {
            return;
        }
        else {
            electrodeContext.clearRect(0, 0, electrodeCanvas.width, electrodeCanvas.height);
        }

        //
        // Render the latest data.
        //
        // This function is NOT necessarily called for every (timestamp, data) pair in the
        // data stream - it is called only when the visualisation system needs a new image
        // to display, and is always passed the most recent (timestamp, data) pair.
        //
        // Start by assessing the game size.
        //

        // Game Image Drawing
        drawGame(dprChanged);

        //updating game counter
        updateGameInfoTable();

        //doing the stimulation electrode stuff
        drawElectrodeVisualiser(dprChanged);
        updateStoredData(browserTimestampMs);
    }

    function drawGame(dprChanged) {
        if (latestEventsData?.state == 'done') {
            gameImg.src = doneImg;
        }
        else if (latestEventsData?.b64_frames != null) {
            gameImg.src = 'data:image/png;base64,' + latestEventsData.b64_frames;
        }
        else if (latestEventsData?.b64_frames === '') {
            gameImg.src = noSignalImg;
        }
    }

    function updateGameInfoTable() {
        stepsElement.textContent = latestEventsData.game_step;
        observationsElement.textContent = `${latestEventsData.obs.join(', ')}`;
        actionElement.textContent = latestEventsData.action;
        encodeFreqsElement.textContent = `${latestEventsData.encode_freqs.join(', ')}`;
        decodeLogitsElement.textContent = `${latestEventsData.decode_logits.map(p => p.toFixed(3)).join(', ')}`;
        stepRewardElement.textContent = latestEventsData.step_reward.toFixed(3);
        totalRewardElement.textContent = latestEventsData.total_reward.toFixed(3);
    }

    function drawElectrodeVisualiser(dprChanged) {
        const electrodeContainer = electrodeCanvas.parentElement;
        const electrodeCanvasSize = electrodeContainer.clientWidth;
        const electrodeScale = electrodeCanvas.width / electrodeCanvasSize;

        // Resize electrode canvas if needed
        if (dprChanged || electrodeCanvas.width !== Math.round(electrodeCanvasSize * dpr) || electrodeCanvas.height !== Math.round(electrodeCanvasSize * dpr)) {
            electrodeCanvas.width = Math.round(electrodeCanvasSize * dpr);
            electrodeCanvas.height = Math.round(electrodeCanvasSize * dpr);
        }

        const hiddenElectrodes = [0, 7, 56, 63];
        const padding = 8;
        const gridWidth = electrodeCanvasSize - 2 * padding;
        const gridHeight = electrodeCanvasSize - 2 * padding;

        const cellWidth = gridWidth / 8;
        const cellHeight = gridHeight / 8;

        for (let i = 0; i < 64; i++) {
            let radius = Math.min(cellWidth, cellHeight) / 2 * 0.8;
            var row_index = get_row_index(i);
            if (!row_index) continue;

            let color = '#000000';
            let alpha = 0.25;

            if (hiddenElectrodes.includes(i)) {
                continue; // Skip corner electrodes
            } else if (stims[i] > 0) {
                color = stimColor;
                alpha = 1.0;
                stims[i]--;
            }

            const centerX = padding + row_index['col'] * cellWidth + cellWidth / 2;
            const centerY = padding + row_index['row'] * cellHeight + cellHeight / 2;

            electrodeContext.globalAlpha = alpha;
            electrodeContext.fillStyle = color;
            electrodeContext.beginPath();
            electrodeContext.arc(centerX * electrodeScale, centerY * electrodeScale, radius * electrodeScale, 0, 2 * Math.PI);
            electrodeContext.fill();

            // Draw spike activity separately
            if (spikeDecay[i] > 0) {
                // Use a gradient for spikes: if the spike count is 1, use the low color, otherwise interpolate between low and high colors where the max spike count is 5.
                const spikeColorIndex = Math.min(spikes[i], 5);
                color = spikeColors[spikeColorIndex];
                alpha = spikeDecay[i] / decayFrames;

                electrodeContext.globalAlpha = alpha;
                electrodeContext.fillStyle = color;
                electrodeContext.beginPath();
                electrodeContext.arc(centerX * electrodeScale, centerY * electrodeScale, radius * electrodeScale, 0, 2 * Math.PI);
                electrodeContext.fill();
            }
        }

        electrodeContext.globalAlpha = 1.0;
    }

    function updateStoredData(browserTimestampMs) {
        var deltaT = browserTimestampMs - drawTime
        if (deltaT > 50) {
            stims.fill(0)
        }

        // Exponential decay for spikes
        for (let i = 0; i < 64; i++) {
            if (spikeDecay[i] > 0) {
                spikeDecay[i]--;
                if (spikeDecay[i] === 0) {
                    spikes[i] = 0; // Reset spike count when decay is finished
                }
            }
        }
    }

    // Call reset once to initialize the visualiser
    reset();

    return {
        // Settings
        bufferMs: (1000 / 60) * 10, // Optional, default is 1000 / 60

        // Functions
        reset,
        attributesReset,    // Optional
        attributesUpdated,  // Optional
        process,
        draw
    };
}
