from common import tf, k, np, plt, tm
from color_codes import *

def train_and_evaluate(fashion_model, train_images, train_labels, test_images, test_labels, class_names):
    fashion_model.fit(train_images, train_labels, epochs=10)
    print('Training Successful\n')

    test_loss, test_acc = fashion_model.evaluate(test_images, test_labels, verbose=2)
    print('Testing Successful\n')

    probability_model = k.Sequential([fashion_model, k.layers.Softmax()])

    #Time predictions
    start_time = tm.time()
    predictions = probability_model.predict(test_images)
    total_time = tm.time() - start_time
    avg_time = total_time /len(predictions)

    #Outcomes
    correct = 0
    incorrect = 0
    for num in range(len(predictions)):
        if test_labels[num] == np.argmax(predictions[num]):
            outcome = f'{Colors.SUCCESS}Correct{Colors.END}'
            correct += 1
        else:
            outcome = f'{Colors.FAIL}Incorrect{Colors.END}'
            incorrect += 1
        print(str(num) + ") Prediction:", np.argmax(predictions[num]), "| Actual:", test_labels[num], "| Outcome:", outcome)
    print("\n")

    success_rate = (correct / len(predictions)) * 100


    #Test image prediction
    image_id = np.random.randint(0, len(test_images))
    prediction_image = test_images[image_id]
    prediction_image = (np.expand_dims(prediction_image,0))
    prediction = probability_model.predict(prediction_image)

    if test_labels[image_id] == np.argmax(prediction):
        outcome = f'{Colors.SUCCESS}Correct{Colors.END}'
    else:
        outcome = f'{Colors.FAIL}Incorrect{Colors.END}'
    print("TEST) Prediction:", np.argmax(prediction), "| Actual:", test_labels[image_id], "(" + class_names[train_labels[image_id]] + ")" + "| Outcome:", outcome)

    #plt UI for displaying data and statistics
    correct_col = '#00caa1'
    incorrect_col = '#e94560'
    info_col = '#00d0d2'

    fig = plt.figure(figsize=(14, 8), facecolor='#1a1a2e')
    fig.suptitle('Fashion Model Evaluation', fontsize=20, fontweight='bold', color='white', y=0.98)

    gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.35,
        left=0.07, right=0.97, top=0.91, bottom=0.08)

    stat_style = dict(facecolor='#16213e', edgecolor='#0f3460', linewidth=2)

    #Stat box helper
    def stat_box(ax, title, value, subtitle='', value_color='#e94560'):
        ax.set_facecolor('#16213e')
        for spine in ax.spines.values():
            spine.set_edgecolor('#0f3460')
            spine.set_linewidth(2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(0.5, 0.65, value, transform=ax.transAxes, fontsize=28,
            fontweight='bold', color=value_color, ha='center', va='center')
        ax.text(0.5, 0.25, title, transform=ax.transAxes, fontsize=11, color='#a0a0c0', ha='center', va='center')
        if subtitle:
            ax.text(0.5, 0.10, subtitle, transform=ax.transAxes, fontsize=8, color='#606080', ha='center', va='center')

    #Stat boxes
    ax1 = fig.add_subplot(gs[0, 0])
    stat_box(ax1, 'Success Rate', f'{success_rate:.1f}%', value_color=correct_col)

    ax2 = fig.add_subplot(gs[0, 1])
    stat_box(ax2, 'Avg Time per Prediction', f'{avg_time * 1000:.2f}ms', f'Total: {total_time:.2f}s', value_color=info_col)

    ax3 = fig.add_subplot(gs[0, 2])
    stat_box(ax3, 'Predictions Completed', f'{len(predictions):,}', f'{correct} correct - {incorrect} incorrect', value_color=info_col)

    #Bar chart 1
    ax4 = fig.add_subplot(gs[1, 0:1])
    ax4.set_facecolor('#16213e')
    for spine in ax4.spines.values():
        spine.set_edgecolor('#0f3460')
        spine.set_linewidth(2)

    bars = ax4.bar(['Successful', 'Failed'], [correct, incorrect],
       color=[correct_col, incorrect_col], width=0.3,
       edgecolor='white', linewidth=0.5)

    ax4.set_xlim(-0.5, 1.5)

    for bar, val in zip(bars, [correct, incorrect]):
        ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(correct, incorrect) * 0.01,
        f'{val:,}', ha='center', va='bottom', color='white', fontsize=12, fontweight='bold')

    ax4.set_title('Successful vs Failed Predictions', color='white', fontsize=13, fontweight='bold', pad=10)
    ax4.set_ylabel('Count', color='#a0a0c0', fontsize=10)
    ax4.tick_params(colors='#acacac', labelsize=10)
    ax4.set_facecolor('#16213e')
    ax4.yaxis.set_tick_params(labelcolor='#a0a0c0')
    ax4.set_ylim(0, max(correct, incorrect) * 1.15)
    ax4.yaxis.grid(True, color='#0f3460', linewidth=0.8, linestyle='--')
    ax4.set_axisbelow(True)

    #Bar chart 2
    ax4b = fig.add_subplot(gs[1, 1])
    ax4b.set_facecolor('#16213e')
    for spine in ax4b.spines.values():
        spine.set_edgecolor('#0f3460')
        spine.set_linewidth(2)

    class_correct = {name: 0 for name in class_names}
    for num in range(len(predictions)):
        if test_labels[num] == np.argmax(predictions[num]):
            class_correct[class_names[test_labels[num]]] += 1

    counts = [class_correct[name] for name in class_names]

    bars_b = ax4b.bar(class_names, counts, color=correct_col, edgecolor='white', linewidth=0.5, width=0.6)

    for bar, val in zip(bars_b, counts):
        ax4b.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(counts) * 0.01,
        str(val), ha='center', va='bottom', color='white', fontsize=7)

    ax4b.set_title('Correct Predictions by Clothing Type', color='white', fontsize=11, fontweight='bold', pad=10)
    ax4b.set_ylabel('Correct Predictions', color='#a0a0c0', fontsize=9)
    ax4b.tick_params(colors='#a0a0c0', labelsize=7)
    ax4b.set_xticklabels(class_names, rotation=35, ha='right')
    ax4b.yaxis.set_tick_params(labelcolor='#a0a0c0')
    ax4b.set_ylim(0, max(counts) * 1.15)
    ax4b.yaxis.grid(True, color='#0f3460', linewidth=0.8, linestyle='--')
    ax4b.set_axisbelow(True)

    #Test image prediction
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.set_facecolor('#16213e')
    for spine in ax5.spines.values():
        spine.set_edgecolor('#0f3460')
        spine.set_linewidth(2)
    ax5.imshow(test_images[image_id], cmap='Blues')
    ax5.set_xticks([])
    ax5.set_yticks([])
    pred_label = class_names[np.argmax(prediction)]
    actual_label = class_names[test_labels[image_id]]
    match = np.argmax(prediction) == test_labels[image_id]
    ax5.set_title(f'Test Random Prediction #{image_id+1}', color='white', fontsize=11, fontweight='bold')

    if match:
        outcome_text = 'Correct'; outcome_color = correct_col
    else:
        outcome_text = 'Incorrect'; outcome_color = incorrect_col

    ax5.set_xlabel(f'{outcome_text}) Predicted: {pred_label} | Actual: {actual_label}',
                   color=outcome_color, fontsize=9)

    plt.savefig('evaluation_dashboard.png', dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
    plt.show()


