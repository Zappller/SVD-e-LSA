# 1. (3 frases de tecnologia, 3 de esportes) com palavras temáticas repetidas
documentos = {
  "O computador novo tem um processador muito rápido",
  "O computador roda programas pesados com uma placa de vídeo potente",
  "O processador e a placa de vídeo melhoram o desempenho do computador",
  "O time do atacante venceu o jogo no estádio",
  "O time marcou um gol e venceu o campeonato",
  "A torcida do time comemorou a vitória do jogo no estádio",
  "O time usa o computador e o processador para analisar o jogo"
};
n = numel(documentos); #Conta os elementos do documento

# palavras de ligação a se desconsiderar (stopwords)
stop = {"o","a","os","as","um","uma","do","da","dos","das","de","em","no","na", ...
        "nos","nas","para","por","com","e","tem","muito"}; 

# 2. Tokenização + remoção das palavras de ligação + TF-IDF
tokens = cell(n, 1); #Reserva uma lista de 6 posições vazias, onde ficarão as palavras de cada documento
# laço de repetição que remove stopwords e Guarda as palavras limpas do documento
for i = 1:n
  t = strsplit(lower(documentos{i}), ' ');
  t = t(cellfun(@length, t) >= 2);
  t = t(~ismember(t, stop));        
  #Guarda as palavras limpas do documento  
  tokens{i} = t;
end

termos = unique([tokens{:}]); #abre as 6 listas e os colchetes juntam tudo numa só, removendo repetições e pondo em ordem alfabetica
V = numel(termos); #Coleta a quantas palavras diferentes os documentos após passar pelo tratamento anterior

#Monta a matriz de contagem, com uma linha por documento e uma coluna por palavra do vocabulário
tf = zeros(n, V);
for i = 1:n
  [~, loc] = ismember(tokens{i}, termos); #com duas saídas devolve a posição de cada palavra do documento no vocabulário
  #soma 1 na célula correspondente a cada ocorrência, então uma palavra repetida no mesmo documento conta mais de uma vez.
  for j = loc
    tf(i, j) += 1;
  end
end

df  = sum(tf > 0, 1); #vira verdadeiro/falso, e soma cada coluna. Resultado: em quantos documentos cada palavra aparece
idf = log((1 + n) ./ (1 + df)) + 1; #Peso de raridade

matriz_tfidf = tf .* idf;
matriz_tfidf = matriz_tfidf ./ sqrt(sum(matriz_tfidf .^ 2, 2));

# 3. SVD com 2 tópicos latentes
k = 2;
[U, S, Vt] = svd(matriz_tfidf, 'econ');
matriz_lsa  = U(:, 1:k) * S(1:k, 1:k);
componentes = Vt(:, 1:k)';

# 4. Gráfico 1: documentos no espaço dos 2 tópicos
grupo = [1 1 1 2 2 2 3];     # 1 = tecnologia, 2 = esportes, 3 = mista (doc 7)
cores = {[0.1 0.4 0.8], [0.9 0.4 0.1], [0.2 0.7 0.3]};   # azul, laranja, verde
nomes_grupo = {"Tecnologia", "Esportes", "Mista"};

figure(1); clf; hold on;
for g = 1:numel(nomes_grupo)
  idx = find(grupo == g);
  h(g) = plot(matriz_lsa(idx, 1), matriz_lsa(idx, 2), 'o', ...
              'MarkerSize', 12, 'MarkerFaceColor', cores{g}, 'MarkerEdgeColor', 'k');
end
for i = 1:n
  text(matriz_lsa(i, 1) + 0.03, matriz_lsa(i, 2) + 0.03, sprintf("Doc %d", i), 'FontSize', 11);
end
line(xlim(), [0 0], 'Color', [0.6 0.6 0.6]);   # eixos de referência
line([0 0], ylim(), 'Color', [0.6 0.6 0.6]);
xlabel("Tópico 1"); ylabel("Tópico 2");
title("Documentos no espaço dos tópicos latentes");
legend(h, nomes_grupo, 'Location', 'best');
grid on; hold off;

# 5. Gráfico 2: palavras mais fortes de cada tópico (valor absoluto do peso)
ntop = 5;
figure(2); clf;
for i = 1:k
  pesos = abs(componentes(i, :));
  [~, idx] = sort(pesos, 'descend');
  idx = idx(1:ntop);

  subplot(1, k, i);
  barh(pesos(idx(end:-1:1)));                  # maior peso fica no topo
  set(gca, 'ytick', 1:ntop, 'yticklabel', termos(idx(end:-1:1)));
  xlabel("Peso absoluto");
  title(sprintf("Tópico %d", i));
  grid on;
end
disp('Pressione Enter para fechar as figuras...');
pause;